"""IdleToken's single-machine, single-model protocol adapter.

The coordinator owns the public API. The private loopback listener exposes
only the routes the coordinator needs. It never serves an upstream dashboard,
admin actions, model discovery or arbitrary file access.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import contextlib
import re
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "packages")]
import basalt_runtime
import strata_runtime
from session_state import NativeLifetime

CATALOG = basalt_runtime.CATALOG


def require(value, why):
    if not value:
        raise ValueError(why)


def apply_sampling(body, defaults):
    """Defaults only. Preserve explicit zero and never rewrite malformed bodies."""
    if not defaults:
        return body
    try:
        req = json.loads(body)
        if not isinstance(req, dict):
            return body
        for source, key in (("temperature", "temperature"), ("topP", "top_p")):
            if source in defaults:
                req.setdefault(key, defaults[source])
        return json.dumps(req, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        return body


def _tool_fields_returned(messages, required):
    """Only hint on a complete, ID-matched batch that supplies the requested fields."""
    if not isinstance(required, list) or not required or not all(isinstance(k, str) for k in required):
        return False
    missing = set(required)
    seen = set()
    for message in reversed(messages):
        if not isinstance(message, dict):
            return False
        if message.get("role") != "tool":
            calls = message.get("tool_calls")
            if missing or not seen or message.get("role") != "assistant" or not isinstance(calls, list):
                return False
            ids = [call.get("id") for call in calls if isinstance(call, dict)]
            return (len(calls) == len(ids) == len(seen) and all(isinstance(i, str) for i in ids)
                    and set(ids) == seen)
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id or call_id in seen:
            return False
        seen.add(call_id)
        content = message.get("content")
        if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
            content = content[0].get("text") if content[0].get("type") == "text" else None
        if not isinstance(content, str):
            return False
        try:
            result = json.loads(content)
        except (ValueError, RecursionError):
            return False
        if not isinstance(result, dict):
            return False
        missing.difference_update(k for k, value in result.items() if value is not None)
    return False


def basalt_tool_format(req, dialect):
    """Expose the JSON answer branch of Basalt's tool-or-schema grammar to Qwen."""
    if getattr(dialect, "name", None) not in ("qwen", "qwen4") or not req.get("tools"):
        return req
    choice = req.get("tool_choice")
    if choice not in (None, "auto") and not (isinstance(choice, dict) and choice.get("type") == "auto"):
        return req
    fmt = req.get("response_format")
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
        return req
    spec = fmt.get("json_schema")
    if not isinstance(spec, dict) or spec.get("strict") is not True:
        return req
    schema = spec.get("schema")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return req
    messages = req.get("messages")
    if (not isinstance(messages, list) or not messages or not isinstance(messages[0], dict)
            or not _tool_fields_returned(messages, schema.get("required"))):
        return req

    # Qwen's template sees the tools but not the output constraint. Keep both
    # branches available. Never put caller-supplied schema or results in a system turn.
    hint = ("Use tools for any remaining requested steps. Once the task is complete, "
            "return a single JSON object starting with {, without Markdown or further tool calls.")
    first = messages[0]
    if first.get("role") not in ("system", "developer"):
        return {**req, "messages": [{"role": "system", "content": hint}, *messages]}
    content = first.get("content")
    if isinstance(content, str):
        content = content + "\n\n" + hint
    elif isinstance(content, list):
        content = [*content, {"type": "text", "text": hint}]
    else:
        return req
    return {**req, "messages": [{**first, "content": content}, *messages[1:]]}


def check_image_parts(req):
    """The private route only accepts inline image data. No video or audio."""
    for message in req.get("messages", []):
        parts = message.get("content") if isinstance(message, dict) else None
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in ("video", "video_url", "input_video", "audio", "audio_url", "input_audio"):
                raise ValueError("Only text and inline images are supported")
            if kind in ("image_url", "input_image", "image"):
                url = part.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url")
                require(isinstance(url, str) and re.match(r"data:image/[\w.+-]+;base64,", url, re.I),
                        "Use an inline base64 image")


def _tool_capabilities(module, service, engine):
    """Use the same live input/output hooks for /props and the ready receipt."""
    try:
        if engine == "basalt":
            owner, accept, emit = service.dialect, "forced_opening", "parser"
        elif engine == "strata":
            owner, accept, emit = module, "tool_choice_of", "openai_chunks"
        else:
            return False, False
        return callable(getattr(owner, accept, None)), callable(getattr(owner, emit, None))
    except Exception:
        return False, False


def _strict_schema(module, service, engine):
    """Check local format handling without a prompt, engine call or request state."""
    try:
        if engine == "basalt":
            if service.grammar_engine is not True:
                return False
            from serve import handler_raw
        elif engine != "strata":
            return False
        for schema, valid, invalid in (
            ({"type": "object", "properties": {"n": {"type": "integer"}},
              "required": ["n"], "additionalProperties": False}, '{"n":1}', '{"n":"1"}'),
            ({"type": "array", "items": {"type": "integer"}}, '[1]', '["1"]'),
        ):
            fmt = {"type": "json_schema", "json_schema": {"name": "check", "strict": True, "schema": schema}}
            if engine == "basalt":
                # Some builds only accept object roots. Others can parse
                # the envelope but do not send a grammar to the engine.
                if handler_raw.check_format(fmt) is not True or service.grammar_for(
                        None, None, None, fmt) != {"kind": "json_schema", "schema": schema}:
                    return False
            else:
                # Use the selected serving module's validator, including
                # its strict handling of trailing prose and truncation.
                _, validator = module.prepare_format(fmt, [], inject_prompt=False)
                if module.validated_json(valid, validator, "stop") != valid:
                    return False
                for reply, finish in ((invalid, "stop"), (valid + "!", "stop"), (valid, "length")):
                    try:
                        module.validated_json(reply, validator, finish)
                    except module.StructuredOutputError:
                        continue
                    return False
        return True
    except Exception:
        # Optional support must never break ordinary text service.
        return False


def private_api(module, model, ctx, engine, defaults=None, vision=False, resource_sample=None,
                transport=None, startup_check=None, native=None, review=None, app_caps=False):
    factory = module.make_handler
    native = native or NativeLifetime()
    if transport:
        transport.install(module, engine, resource_sample, native)

    def handler(target, *args, **kw):
        upstream = factory(target, *args, **kw)

        class Local(upstream):
            def _route(self):
                pass

            def _identity(self):
                return {}

            def _resetting(self):
                return False

            def _desktop_service(self):
                return target.shown() if engine == "basalt" and target.services else (
                    target if engine != "basalt" else None)

            def _require_native(self):
                if not native.accepts(self._desktop_service()):
                    raise RuntimeError("Native service unavailable")

            def _body(self, *args, **kwargs):
                body = super()._body(*args, **kwargs)
                if self.path == "/v1/chat/completions":
                    return apply_sampling(body, defaults)
                return body

            def _openai(self, req):
                self._require_native()
                if vision:
                    check_image_parts(req)
                if engine == "basalt":
                    req = basalt_tool_format(req, self.svc.dialect)
                return super()._openai(req)

            def _tokenize(self, req):
                self._require_native()
                if engine != "basalt" or "messages" not in req:
                    return super()._tokenize(req)
                from serve import handler_raw
                svc = self.svc
                if vision:
                    check_image_parts(req)
                req = basalt_tool_format(req, svc.dialect)
                # V100's handler uses the shared frontend. Other releases use
                # the model dialect. Match each build's own chat conversion.
                convert = getattr(handler_raw, "openai_to_messages", None) or svc.dialect.openai_to_messages
                messages, tools, kw = convert(req)
                tools, force = handler_raw.forced_call(req.get("tool_choice"), tools, svc.dialect.forced_opening)
                handler_raw.check_format(req.get("response_format"))
                kw.update(svc.dialect.format_kwargs(req.get("response_format")))
                if vision and (media := handler_raw.media_of(messages)):
                    # Use the serving build's count path. It serializes the
                    # encoder and releases the embeddings even on cancellation.
                    self._take_turn()
                    count = svc.count_media_tokens(messages, tools, kw, force, self._image_access(), media)
                    self._json(200, {"input_tokens": count})
                    return
                ids = svc.encode_prompt(messages, tools, kw, force=force)
                self._json(200, {"tokens": ids})

            def parse_request(self):
                if not super().parse_request():
                    return False
                self.resource_request = False
                self._route()
                allowed = ((self.command == "GET" and self.path in ("/health", "/ready", "/props")) or
                           (self.command == "POST" and self.path in
                            ("/tokenize", "/v1/chat/completions")))
                if not allowed or "Origin" in self.headers:
                    self.close_connection = True
                    self.send_error(403)
                    return False
                if self.command == "POST" and ((startup_check and startup_check.state != "passed")
                        or not native.accepts(self._desktop_service()) or not self._model_state()[0]):
                    self.close_connection = True
                    self.send_error(503)
                    return False
                return True

            def log_message(self, *_):
                # Requests, headers and prompt text must not reach the support logs.
                pass

            def _model_state(self):
                service = self._desktop_service()
                if engine == "basalt":
                    loaded = (service is not None and not service.loading and service.loaded()
                              and service.model == model)
                    actual = service.engine.max_context if loaded else None
                else:
                    loaded = target.loaded() and target.model == model
                    actual = target.reported_ctx() if loaded else None
                encoder = getattr(service, "vision", None) if engine == "basalt" else None
                has_vision = vision and getattr(encoder, "mode", None) == "dynamic"
                return loaded and actual == ctx and (not vision or has_vision), service, actual, has_vision

            def do_GET(self):
                # /health is also polled during an active call after 15s of
                # silence. A bounded, intentional reset is alive, but can
                # never mint a /ready receipt or return stale /props.
                resetting = self._resetting()
                live_reset = self.path == "/health" and resetting
                ready, service, actual, has_vision = ((False, None, None, False)
                                                      if resetting or native.failed else self._model_state())
                if ready and startup_check:
                    ready = startup_check.poll(service)
                if ready:
                    ready = native.accepts(service, ready=True)
                failed = native.failed or (startup_check and startup_check.state == "failed")
                body = b'{"status":"ok"}' if ready or live_reset else b'{"status":"loading"}'
                if failed:
                    body = b'{"status":"failed"}'
                elif ready and self.path == "/ready":
                    receipt = dict(status="ok", pid=os.getpid(), **self._identity())
                    if has_vision:
                        receipt["vision"] = True
                    if review:
                        if app_caps and engine in ("basalt", "strata"):
                            receipt["tools"] = all(_tool_capabilities(module, service, engine))
                            receipt["structured"] = _strict_schema(module, service, engine)
                        receipt["reviewSha256"] = review
                    body = json.dumps(receipt, separators=(",", ":")).encode()
                elif ready and self.path == "/props":
                    # The coordinator checks the live window before exposing
                    # its app alias. Never forward paths, templates or settings.
                    accepts, emits = _tool_capabilities(module, service, engine)
                    props = {
                        "default_generation_settings": {"n_ctx": actual},
                        "chat_template_caps": {"supports_tools": accepts, "supports_tool_calls": emits},
                        "modalities": {"vision": has_vision},
                    }
                    # Only the desktop host requests this bounded numeric projection.
                    # Do not enumerate processes or touch GPU counters on inference.
                    if resource_sample and (self.resource_request or self.headers.get("X-IdleToken-Resources") == "1"):
                        try:
                            props["resources"] = resource_sample(
                                service.engine if engine == "basalt" else target.engine)
                        except Exception:
                            # Driver/OS access may disappear between readiness and sampling.
                            props["resources"] = None
                    body = json.dumps(props, separators=(",", ":")).encode()
                self.send_response(500 if failed else 200 if ready or live_reset else 503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return transport.wrap(Local, target, engine, model, ctx) if transport else Local

    module.make_handler = handler


def clean_environment(work, cc, component_root=None):
    native = strata_runtime.library_dir(component_root or ROOT, cc)
    # No inherited engine settings, model search paths, platform credentials or
    # proxy credentials. Python is always invoked in isolated (-I) mode.
    keep = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "LANG",
            "LC_ALL", "LC_CTYPE", "TMP", "TEMP", "TMPDIR", "NUMBER_OF_PROCESSORS",
            "IDLETOKEN_DISTRIBUTION_OFFLINE"}
    for key in list(os.environ):
        if key.upper() not in keep:
            del os.environ[key]
    if os.name == "nt":
        system = Path(os.environ["SYSTEMROOT"])
        safe_path = [native, system / "System32", system]
    else:
        safe_path = [native, Path("/usr/bin"), Path("/bin")]
    os.environ.update(HOME=str(work), USERPROFILE=str(work), XDG_CONFIG_HOME=str(work),
                      XDG_CACHE_HOME=str(work), HF_HUB_OFFLINE="1",
                      NO_PROXY="127.0.0.1,localhost", PYTHONNOUSERSITE="1",
                      PATH=os.pathsep.join(map(str, safe_path)))
    if sys.platform == "linux":
        os.environ["LD_LIBRARY_PATH"] = str(native)
    if sys.platform != "darwin":
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    pem = ROOT / "packages" / "certifi" / "cacert.pem"
    if pem.is_file():
        os.environ["SSL_CERT_FILE"] = str(pem)
    os.chdir(work)


def preflight_keys(raw):
    """A host-supplied narrowing of the trusted catalog, never an authority."""
    if raw is None:
        return None
    keys = json.loads(raw)
    require(isinstance(keys, list) and all(isinstance(k, str) and k for k in keys)
            and len(set(keys)) == len(keys), "Invalid preflight scope")
    return frozenset(keys)


def candidates(opts):
    device = "metal" if sys.platform == "darwin" else (
        ("gb10" if opts.unified else "blackwell") if opts.cc in (120, 121) else "cuda")
    require(device == "metal" or opts.cc >= 75 or
            strata_runtime.supported(opts.cc, opts.unified, opts.vram_total), "Unsupported device")
    build = basalt_runtime.resolve(opts.cc, opts.unified)
    preflight = getattr(opts, "preflight", False)
    allowed = getattr(opts, "plan_keys", None) if preflight else None
    for profile in CATALOG["profiles"]:
        if allowed is not None and profile["key"] not in allowed:
            continue
        if preflight and getattr(opts, "key", "auto") not in ("auto", profile["key"]):
            continue
        if profile.get("component"):  # separate signed program and planner
            continue
        if CATALOG["models"][profile["family"]]["id"] != opts.model:
            continue
        if opts.quant and opts.quant != profile["quant"]:
            continue
        supported = device
        if profile["engine"] == "basalt":
            if not build:
                continue
            supported = "gb10" if opts.unified else build["device"]
        if supported in profile["devices"] and opts.ctx in profile["contexts"]:
            if "adapterFamily" in profile:
                yield dict(profile, catalogFamily=profile["family"], family=profile["adapterFamily"])
            else:
                yield profile


def adapter_for(profile):
    if profile["engine"] == "basalt":
        import basalt_adapter as adapter
    else:
        require(profile["engine"] == "strata", "Unsupported engine")
        import strata_adapter as adapter
    return adapter


def component_for(profile, opts):
    if profile["engine"] == "basalt":
        build = basalt_runtime.for_profile(profile, opts.cc, opts.unified)
        return build["component"] if build else None
    family = strata_runtime.family_for(profile, sys.platform == "darwin")
    return strata_runtime.component(family, opts.cc)


def weight_paths(opts, profile):
    first = Path(opts.path)
    files = [CATALOG["assets"][key] for key in profile["files"]]
    root = first.parents[len(Path(files[0]["file"]).parts) - 1]
    paths = []
    for item in files:
        rel = Path(item["file"])
        require(not rel.is_absolute() and ".." not in rel.parts, "Invalid filename")
        f = root
        for component in rel.parts:
            f /= component
            require(not f.is_symlink(), "Invalid linked dependency")
        require(f.is_file() and f.stat().st_size == item["bytes"],
                "Invalid or missing model dependency")
        paths.append(f)
    require(first.is_absolute() and first == paths[0], "Wrong package")
    return paths


@lru_cache(maxsize=1)
def runtime_stamp():
    # Match identical local implementations, independent of other targets
    # and unrelated builds in the release catalog. Bind this program and its
    # own dependencies separately below.
    h = hashlib.sha256()
    for name in (ROOT / "bootstrap.list").read_text(encoding="ascii").splitlines():
        if not re.fullmatch("[a-z_0-9]+[.]py", name):
            raise ValueError("Invalid adapter manifest")
        h.update(name.encode())
        h.update(hashlib.sha256((ROOT / name).read_bytes()).digest())
    return h.hexdigest()


def component_stamp(target, name):
    if basalt_runtime.RUNTIME:
        return basalt_runtime.component_identity(name)
    path = ROOT / "components.json"
    if path.is_file():
        index = json.loads(path.read_bytes())
        require(index["target"] == target, "Wrong component target")
        packs = index["packs"]
        pack = packs[name]
        return [pack["sha256"], packs[pack["shared"]]["sha256"] if pack["shared"] else None]
    # Development trees without split packages still bind this component,
    # the interpreter, adapter dependencies and the selected target.
    lock = json.loads((ROOT / "runtime.lock.json").read_bytes())
    pins = lock[target]
    return [pins[name], pins.get("wheels"), pins.get("python"), lock.get("source")]


def comparable_port_plan(row, opts, answer):
    # A partial plan remains uncertain. Only bind a native decision for the
    # requested window, never an unmeasured fit or a conflicting snapshot.
    if (row["effectiveContext"] != opts.ctx or (row["gpuBytes"] or 0) > opts.vram
            or (row["ramBytes"] or 0) > opts.ram):
        return False
    if row["status"] == "estimated":
        return True
    if row["status"] != "unknown":
        return False
    if row["reason"] == "FLASH_PARTIAL_FIT":
        return answer.get("fitsGpu") is True
    return (row["reason"] == "MUSE_COARSE_FIT" and type(answer.get("dflash")) is bool
            and (row["gpuBytes"] or 0) > 0 and row["ramBytes"] is not None)


def indexed_members(target, component):
    """Read only the host's immutable snapshot. Do not inspect a user cache."""
    if basalt_runtime.RUNTIME:
        indexes = map(json.loads, basalt_runtime.RUNTIME["indexes"])
    else:
        path = ROOT / "components.json"
        if not path.is_file():
            return None
        indexes = [json.loads(path.read_bytes())]
    for index in indexes:
        if index.get("target") == target:
            return index["packs"][component]["files"]
    return None


@lru_cache(maxsize=16)
def owner_program(target, component):
    """Only a program bound to the host's verified component index can opt in.

    The receipt is a member of its own immutable pack. Use its digest only
    for checking the native protocol and matching measurements.
    """
    if component not in ("basalt", "qwen", "muse", "flash", "deepseek"):
        return None
    files = indexed_members(target, component)
    if files and any(f["path"] == component + "/owner-kv-v1.json" and not f["executable"] for f in files):
        program, = (f for f in files if f["executable"])
        return program["sha256"]
    return None


def linux_port_hash(component, pin):
    """A rebuilt port has its own measurement identity and no ITKV1 grant."""
    files = indexed_members("linux-x64", component)
    if files is None:  # Source-only planning, without split packages.
        return pin["sha256"]
    root = {"basalt_ampere": "sm86", "basalt_ada": "sm89"}[component]
    program, = (f for f in files if f["executable"])
    require(program["path"] == root + "/native/idletoken-inference"
            and re.fullmatch("[0-9a-f]{64}", program["sha256"]), "Invalid Linux port program")
    if any(f["path"] == root + "/basalt/linux-build-v1.json" and not f["executable"] for f in files):
        return program["sha256"]
    # Preserve the original archive identity only for the original binary.
    require(program["sha256"] == pin["programSha256"], "Missing Linux port build receipt")
    return pin["sha256"]


def build_hash(opts, profile):
    marker = ROOT / ".idletoken-runtime"
    target = marker.read_text(encoding="ascii").strip() if marker.is_file() else basalt_runtime.TARGET
    runtime = basalt_runtime.RUNTIME
    pins = json.loads(runtime["lockText"] if runtime else
                      (ROOT / "runtime.lock.json").read_text(encoding="utf-8"))[target]
    component = component_for(profile, opts)
    owner_sha = owner_program(target, component)
    if owner_sha:
        return target, owner_sha
    if target == "linux-x64" and component in ("basalt_ampere", "basalt_ada"):
        return target, linux_port_hash(component, pins[component])
    if component.startswith("sm60_") or pins[component].get("build"):
        builds = (runtime["builds"][target] if runtime else
                  json.loads((ROOT / "native-builds.json").read_text(encoding="utf-8")))
        return target, builds[component]["programSha256"]
    return target, pins[component]["sha256"]


def bind_plan(row, opts, profile, answer):
    if not opts.preflight and not getattr(opts, "review", None):
        return
    build = basalt_runtime.resolve(opts.cc, opts.unified)
    port = build and build["component"] != "basalt"
    # Mixed placement and partial fits are useful only for scoped comparisons.
    # Binding them never promotes their fit or makes them production results.
    if port:
        if not comparable_port_plan(row, opts, answer):
            return
    elif row["status"] != "estimated":
        if profile["engine"] != "strata" or row["status"] != "unknown":
            return
        unified_flash = (profile["family"] == "flash" and opts.unified
                         and row["reason"] == "FLASH_UNIFIED" and answer.get("placement") == "unified"
                         and answer.get("expertDiskBytes") == 0 and not answer.get("stream")
                         and row.get("effectiveContext") == opts.ctx and row["ramBytes"] is None
                         and 0 < (row["gpuBytes"] or 0) <= opts.ram)
        # Compare discrete Flash only when the planner accounts for both
        # pools and the lookup table is the sole source of model disk I/O.
        discrete_flash = (profile["family"] == "flash" and not opts.unified
                          and row["reason"] == "FLASH_PARTIAL_FIT" and answer.get("fitsGpu") is True
                          and (answer.get("placement") == "hybrid" or (
                              answer.get("placement") == "resident" and
                              0 < (answer.get("expertGpuBytes") or 0) == answer.get("expertTotalBytes")))
                          and answer.get("expertDiskBytes") == 0
                          and 0 < (answer.get("tableDiskBytes") or 0) == answer.get("ssdBytes")
                          and row["effectiveContext"] == opts.ctx
                          and 0 < (row["gpuBytes"] or 0) <= opts.vram
                          and 0 < (row["ramBytes"] or 0) <= opts.ram)
        resident_muse = (profile["family"] == "muse" and row["reason"] == "MUSE_COARSE_FIT"
                         and type(answer.get("dflash")) is bool and not answer.get("ssdBytes")
                         and not row.get("diskOffload") and (
                             (opts.unified and answer.get("placement") == "unified"
                              and row.get("effectiveContext") == opts.ctx and row["ramBytes"] is None
                              and 0 < (row["gpuBytes"] or 0) <= opts.ram) or
                             (not opts.unified and not row["hybrid"] and answer.get("placement") == "resident"
                              and 0 < (row["gpuBytes"] or 0) <= opts.vram
                              and row["ramBytes"] is not None and 0 <= row["ramBytes"] <= opts.ram)))
        if not (unified_flash or discrete_flash or resident_muse):
            return
    try:
        target, build_sha = build_hash(opts, profile)
        if port and target != basalt_runtime.TARGET:
            return
        row["buildSha256"] = build_sha
        settings = [runtime_stamp(), target, profile, opts.ctx, opts.cc, opts.unified,
                    {k: answer.get(k) for k in ("kv", "placement", "verdict", "prefill",
                                                "stream", "kvResident", "ssdBytes", "dflash")}]
        if answer.get("vision"):
            settings.append({"vision": "dynamic"})
        if profile["family"] == "deepseek" and answer.get("dsparkMode"):
            settings.append({"dsparkMode": answer["dsparkMode"]})
        if profile["engine"] == "strata" and row["reason"] == "FLASH_PARTIAL_FIT" and not port:
            settings.append({"reserveMiB": answer.get("reserveMiB"), "fitsGpu": answer.get("fitsGpu")})
        # A port can use the same memory layout with different verification
        # windows or draft policies. Bind the actual options for both engines.
        decode = (answer.get("decodeOptions") if profile["engine"] == "basalt"
                  else strata_runtime.decode_options(profile, opts, answer))
        if decode:
            settings.append({"decode": decode})
        settings.append(component_stamp(target, component_for(profile, opts)))
        if port:
            settings += [row["reason"], row["gpuBytes"], row["ramBytes"],
                         {k: answer.get(k) for k in (
                             "dsparkMode", "reserveMiB", "fullResidencyBytes", "fitsGpu",
                             "pleMode", "expertCount", "fullExpertCount", "hostExpertBytes")}]
        row["configurationSha256"] = hashlib.sha256(
            json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        # A placement-dependent comparison must opt into the exact layout.
        # A table read, CPU selector and a cache of cold experts impose very
        # different costs even if the quantization and GPU are identical.
        # A GPU-resident expert set can still have a separate host table.
        # Use the same placement boundary as measuredChoice on the desktop.
        host_pool = (row.get("ramBytes") or 0) > 0
        if (row["hybrid"] or row.get("cpuWork") or row.get("diskOffload") or host_pool) and (
                getattr(opts, "vram_total", 0) and getattr(opts, "ram_total", 0)):
            layout = [row["configurationSha256"], opts.vram_total, opts.ram_total,
                      {k: answer.get(k) for k in ("pleMode", "expertCount", "fullExpertCount",
                       "hostExpertBytes", "dsparkMode", "reserveMiB", "cpuWork",
                       "gpuBytes", "ramBytes", "tableDiskBytes", "expertDiskBytes")}]
            row["placementSha256"] = hashlib.sha256(
                json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError):
        # Missing provenance can only invalidate a speed match.
        pass


def launch_recipe(opts, profile, answer):
    """Hash launch decisions even when a partial fit cannot attest performance.

    Strata's elastic expert caches project byte counts from free memory.
    Their routing, slots, residency transitions and actual argument choices
    are binding. Precise measured comparisons also include the byte layout
    in review_digest. Neither path hashes available bytes or temporary paths.
    """
    target, program = build_hash(opts, profile)
    component = component_for(profile, opts)
    decode = (answer.get("decodeOptions") if profile["engine"] == "basalt"
              else strata_runtime.decode_options(profile, opts, answer))
    total = answer.get("expertTotalBytes")
    settings = [
        "local-recipe-v1", runtime_stamp(), target, component, program,
        component_stamp(target, component), profile, opts.model, opts.quant, opts.ctx,
        opts.cc, opts.unified, opts.vram_total, opts.ram_total, opts.max_vram_mb, opts.max_ram_mb,
        {k: answer.get(k) for k in (
            "kv", "placement", "verdict", "prefill", "stream", "kvResident", "reserveMiB",
            "fitsGpu", "vision", "dflash", "dsparkMode", "cpuWork", "pleMode", "tableDiskBytes",
            "fullResidencyBytes", "expertTotalBytes", "expertCount", "fullExpertCount",
            "totalExpertCount", "hostExpertBytes", "expertSlots", "fullArena")},
        {k: None if answer.get(k) is None else answer[k] > 0 for k in (
            "gpuBytes", "ramBytes", "ssdBytes", "expertDiskBytes", "expertGpuBytes")},
        total is not None and answer.get("expertGpuBytes") == total, decode,
    ]
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def review_digest(row, exact):
    # The native host owns the second binding. Keep this fixed array aligned
    # with local_package::review_digest. No free-form options cross this ABI.
    fields = ["local-review-v1", exact, row["key"], row["cc"], row["status"], row["reason"],
              row["effectiveContext"], row["vision"], row["hybrid"], row["diskOffload"],
              row.get("cpuWork"), row["launchRecipeSha256"]]
    if exact:
        fields += [row.get(k) for k in (
            "buildSha256", "configurationSha256", "placementSha256", "gpuBytes", "ramBytes",
            "ssdBytes", "tableDiskBytes", "expertDiskBytes", "expertTotalBytes", "expertGpuBytes")]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def launch_review(value):
    if value is None:
        return None
    require(re.fullmatch(r"[a-f0-9]{64}:[01]:[a-f0-9]{64}", value), "Invalid launch review")
    return value[65] == "1", value[67:]


def check_plan(opts, profile, paths, work):
    """Expose a small typed result. Never send native stderr or file paths to the UI."""
    row = dict(key=profile["key"], cc=opts.cc, status="unknown", reason="PLAN_UNAVAILABLE",
               gpuBytes=None, ramBytes=None, effectiveContext=None)
    if opts.capped:
        # Resource estimates cannot enforce hard limits during generation.
        return dict(row, status="blocked", reason="RESOURCE_LIMIT_UNSUPPORTED")
    engine_root = getattr(opts, "component_root", None)
    if profile["engine"] == "basalt":
        build = basalt_runtime.for_profile(profile, opts.cc, opts.unified)
        if not build:
            return dict(row, status="blocked", reason="DEVICE_UNSUPPORTED")
        if opts.preflight and not engine_root and (ROOT / "components.json").is_file():
            # Browsing may not download native code. The host supplies a
            # verified component directory before the full pre-weight check.
            return dict(row, reason="COMPONENT_PENDING", installed=bool(paths),
                        buildSha256=build_hash(opts, profile)[1])
        files = [basalt_runtime.program(build, engine_root or ROOT),
                 *basalt_runtime.resources(build, engine_root or ROOT, [profile["family"]])]
    elif opts.preflight:
        # The pinned Strata fit modules use only metadata and hardware.
        files = []
    else:
        files = [strata_runtime.program(engine_root or ROOT, profile, opts)]
        if opts.cc in strata_runtime.CUDA12["cc"]:
            files.extend(strata_runtime.libraries(engine_root or ROOT, basalt_runtime.TARGET))
    if any(not path.is_file() or not path.stat().st_size for path in files):
        return dict(row, status="blocked", reason="LOCAL_RUNTIME_MISSING")
    try:
        answer = adapter_for(profile).plan(opts, profile, paths, work)
        row["vision"] = answer.get("vision") is True
        status = answer["status"]
        require(status in ("estimated", "unknown", "blocked"), "Invalid planner status")
        reason = answer.get("reason", "")
        require(isinstance(reason, str) and re.fullmatch(r"[A-Za-z0-9_.-]{0,96}", reason),
                "Invalid planner reason")
        if "metadataGapBytes" in answer:
            gap = answer["metadataGapBytes"]
            require(status == "blocked" and reason == "DISK_SPACE"
                    and type(gap) is int and 0 < gap < (1 << 53), "Invalid metadata deficit")
            row["metadataGapBytes"] = gap
        for name in ("gpuBytes", "ramBytes", "ssdBytes", "tableDiskBytes", "expertDiskBytes",
                     "expertTotalBytes", "expertGpuBytes",
                     "effectiveContext"):
            n = answer.get(name)
            require(n is None or (type(n) is int and 0 <= n < (1 << 53)), "Invalid estimate")
            row[name] = n
        if row["tableDiskBytes"] is not None or row["expertDiskBytes"] is not None:
            require(row["ssdBytes"] == (row["tableDiskBytes"] or 0) + (row["expertDiskBytes"] or 0),
                    "Inconsistent disk estimate")
        cpu = answer.get("cpuWork")
        require(cpu in (None, "selector", "ffn", "ffn+selector", "experts"), "Invalid CPU role")
        if cpu:
            row["cpuWork"] = cpu
        if answer.get("reference") is True:
            row["reference"] = True
        if row["effectiveContext"] is not None and row["effectiveContext"] != opts.ctx:
            return dict(row, status="blocked", reason="CONTEXT_MISMATCH")
        if status == "estimated" and row["effectiveContext"] is None:
            return row
        # UMA has one physical pool. The native card and host allocations
        # are disjoint for Basalt. Strata already gives a combined UMA value.
        if opts.unified:
            if profile["engine"] == "basalt":
                row["gpuBytes"] = (row["gpuBytes"] + row["ramBytes"]
                                   if None not in (row["gpuBytes"], row["ramBytes"]) else None)
            else:
                row["gpuBytes"] = row["ramBytes"]
            row["ramBytes"] = None
        placement = answer.get("placement")
        row["hybrid"] = bool(answer.get("verdict") == "ram" or answer.get("stream")
                             or (placement and placement != "resident") or answer.get("ssdBytes"))
        row["diskOffload"] = bool(placement in ("drive", "ssd_spill") or answer.get("ssdBytes")
                                  or answer.get("stream"))
        if row["diskOffload"] or (cpu and cpu != "selector"):
            row["hybrid"] = True
        row["installed"] = bool(paths)
        row["prepared"] = bool(paths and answer.get("prepared") is True)
        if profile["engine"] == "strata" and status == "estimated":
            if ((row["gpuBytes"] or 0) > (opts.ram if opts.unified else opts.vram) or
                    (row["ramBytes"] or 0) > opts.ram):
                status, reason = "unknown", "RESOURCE_SNAPSHOT_CONFLICT"
        row.update(status=status, reason=reason)
        bind_plan(row, opts, profile, answer)
        if paths and status != "blocked" and (opts.preflight or getattr(opts, "review", None)):
            row["launchRecipeSha256"] = launch_recipe(opts, profile, answer)
            if not opts.preflight and profile["engine"] == "strata":
                # Pass the immutable planner decision to start exactly once.
                opts._strata_launch = answer
        return row
    except (ImportError, FileNotFoundError):
        return dict(row, status="blocked", reason="LOCAL_RUNTIME_MISSING")
    except Exception:
        if not opts.preflight:
            raise
        row.pop("metadataGapBytes", None)
        return row


def preflight_one(opts, profile, work):
    current = argparse.Namespace(**vars(opts))
    current.key, current.quant = profile["key"], profile["quant"]
    paths = []
    if profile["key"] in opts.installed:
        current.path = str(Path(opts.path) / CATALOG["assets"][profile["files"][0]]["file"])
        try:
            paths = weight_paths(current, profile)
        except (ValueError, OSError, IndexError):
            pass  # stale local inventory, use the pre-download route
    return check_plan(current, profile, paths, work)


def preflight_rows(opts, profiles, work):
    # Overlap only the independent Basalt metadata requests. Each profile
    # retains its checks, one shared deadline and its own sparse file. Native
    # GPU plans are serialized in the adapter. No overlap with Strata setup.
    rows = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = {p["key"]: pool.submit(preflight_one, opts, p, work)
                   for p in profiles if p["engine"] == "basalt"}
        for key, future in pending.items():
            rows[key] = future.result()
    return [rows[p["key"]] if p["key"] in rows else preflight_one(opts, p, work)
            for p in profiles]


def reviewed_reset(opts, profile):
    """Only the audited single-slot CUDA protocols can drop a live chain."""
    component = component_for(profile, opts)
    if sys.platform not in ("linux", "win32") or not basalt_runtime.reviewed_profile(opts, profile, component):
        return False
    _, lock = basalt_runtime._shipped()
    name = lock[basalt_runtime.TARGET][component]["file"]
    if profile["engine"] == "basalt":
        return component == "basalt" and name.startswith("basalt-v0.11.0-")
    return (component in ("qwen", "muse", "flash", "deepseek", "cuda12_qwen", "cuda12_muse",
                          "cuda12_flash", "cuda12_deepseek") and "-0.1.93-" in name)


def run(opts, work, extension=None):
    profiles = list(candidates(opts))
    if opts.preflight:
        opts.plan_deadline = time.monotonic() + 45.0
        with contextlib.redirect_stdout(sys.stderr):
            results = preflight_rows(opts, profiles, work)
        print(json.dumps(results, separators=(",", ":"), allow_nan=False))
        return 0

    profile = next((p for p in profiles if p["key"] == opts.key), None)
    require(profile and profile["quant"] == opts.quant, "Invalid model package or window")
    require(1024 <= opts.port < 65536, "Invalid private port")
    paths = weight_paths(opts, profile)
    transport = extension.prepare(sys.modules[__name__], opts, profile) if extension else None
    opts.disk_avail = shutil.disk_usage(paths[0].parent).free
    row = check_plan(opts, profile, paths, work)
    review = getattr(opts, "review", None)
    digest = None
    if review:
        exact, expected = review
        if not exact and profile["engine"] == "basalt":
            raise ValueError("Incomplete native review")
        if row["reason"] in ("RESOURCE_INSUFFICIENT", "RESOURCE_SNAPSHOT_CONFLICT"):
            return 78
        require(row["status"] != "blocked" and row.get("launchRecipeSha256"),
                "[LOCAL_PLAN] " + row["reason"])
        digest = review_digest(row, exact)
        if digest != expected:
            # A reserved process status. No parsing of engine diagnostics,
            # model conversion or service initialization on this path.
            return 78
    require(row["status"] != "blocked", "[LOCAL_PLAN] " + row["reason"])
    # Strata fit rows can be partial, its loader decides in that case. Basalt
    # must be able to produce a complete plan against the real local weights.
    if profile["engine"] == "basalt":
        require(row["status"] == "estimated", "Incomplete native plan")
    resource_sample = None
    if not basalt_runtime.MODEL_STORE:
        try:
            import live_resources
            resource_sample = live_resources.for_launch(opts, profile, paths, row)
        except (ImportError, OSError, IndexError, KeyError):
            pass  # Optional telemetry must not prevent a verified launch.

    native = NativeLifetime()
    startup_check = None
    if getattr(opts, "trial", False):
        from session_state import StartupCheck
        startup_check = StartupCheck(native)

    def configure(module, model, ctx, engine, vision=False):
        private_api(module, model, ctx, engine, profile.get("parameters"), vision, resource_sample,
                    transport=transport, startup_check=startup_check, native=native, review=digest,
                    app_caps=getattr(opts, "app_caps", False))
    with native.monitor():
        code = adapter_for(profile).start(opts, profile, paths, work, configure)
        return 1 if review and code == 78 else code


def main(argv=None, extension=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    if extension:
        extension.arguments(parser)
    parser.add_argument("--cache", type=Path, default=os.environ.get("IDLETOKEN_PLAN_CACHE"))
    parser.add_argument("--installed", action="append", default=[])
    for name in ("key", "model", "quant", "path"):
        parser.add_argument(name)
    for name in ("port", "ctx", "vram", "ram", "unified", "cc", "vram_total",
                 "ram_total", "max_vram_mb", "max_ram_mb", "disk_avail"):
        parser.add_argument(name, type=int)
    opts = parser.parse_args(argv)
    if opts.preflight:
        opts.plan_keys = preflight_keys(os.environ.get("IDLETOKEN_PLAN_KEYS"))
    else:
        opts.review = launch_review(os.environ.get("IDLETOKEN_LOCAL_REVIEW"))
        # Consume negotiation here. clean_environment strips both values
        # before any serving module or native child can inherit them.
        opts.app_caps = bool(opts.review and os.environ.get("IDLETOKEN_APP_CAPS") == "1")
    opts.trial = os.environ.get("IDLETOKEN_LOCAL_TRIAL") == "1"
    require(any(opts.ctx in p["contexts"] for p in CATALOG["profiles"]) and opts.unified in (0, 1),
            "Invalid configuration")
    require((not opts.preflight and opts.cache is None) or (opts.cache and opts.cache.is_absolute()
            and not opts.cache.is_symlink()), "Invalid planner cache")
    opts.capped = bool(opts.max_vram_mb or opts.max_ram_mb)
    component = os.environ.get("IDLETOKEN_COMPONENT_ROOT")
    opts.component_root = Path(component) if component else None
    if opts.component_root:
        require(opts.component_root.is_absolute() and not opts.component_root.is_symlink()
                and opts.component_root.is_dir(), "Invalid component directory")
    elif not opts.preflight and (ROOT / "components.json").is_file():
        raise ValueError("COMPONENT_NOT_READY")
    # During a planning transaction use the private directory held by the
    # host. Never fall back to the working directory when that volume fills.
    try:
        parent = os.environ.get("TMPDIR") if opts.preflight else None
        scratch = tempfile.TemporaryDirectory(prefix="idletoken-", dir=parent)
    except OSError as exc:
        if not opts.preflight:
            raise
        import basalt_sparse
        reason = basalt_sparse.disk_error(exc).code
        print(json.dumps([dict(key=p["key"], cc=opts.cc, status="blocked", reason=reason)
                          for p in candidates(opts)], separators=(",", ":")))
        return 0
    with scratch as tmp:
        work = Path(tmp).resolve()
        clean_environment(work, opts.cc, opts.component_root)
        try:
            return run(opts, work, extension)
        finally:
            os.chdir(ROOT)


if __name__ == "__main__":
    sys.exit(main())
