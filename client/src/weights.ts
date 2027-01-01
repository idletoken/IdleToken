// Weight fetching, front-end half -- the UI side of B1.
//
// Division of labour: **manifest parsing here, downloading in Rust**
// (src-tauri/src/weights.rs). The front end resolves the repo and file name
// because it already imports models/*.json; writing a second model registry in
// Rust would be a third hand-maintained copy, and this repo has already been
// bitten by copies drifting apart (scripts/model_manifest_check.py exists for
// exactly that reason).
//
// The resolution rules correspond line for line with the python block in
// scripts/model_fetch.sh -- both sides must select the same file, or the script
// and the client would download two different sets of weights, with symptoms
// appearing only at load time.

import { invoke } from "@tauri-apps/api/core";
import { mmprojLocalName, mtpDraftLocalName, requiresMtpDraft } from "./models";
import type { ModelManifest, SplitPart } from "./models";
import { catalog } from "./distribution";
import { inTauri } from "./nativeHost";

export interface DownloadTarget {
  repo: string;
  file: string;
  /** Size of the first file. Each additional shard has its own size. */
  expectBytes: number;
  /** The desktop requires an exact SHA-256 for every catalog asset. */
  sha256: string;
  /** Original commit. The host also uses this to resolve the ModelScope pin. */
  revision: string;
  /** Split GGUF: the parts after `file`. Empty = single-file. The engine is
   *  handed `file`; every part must nonetheless land complete and verified. */
  parts: SplitPart[];
  /** Catalog path on disk when different from the remote path. */
  saveAs?: string;
}

/** The name this target has ON DISK. Every question about the local file —
 *  is it there, hash it, download progress, cancel — must ask under this name,
 *  never `file` (which is where it came from). */
export function targetLocalName(t: DownloadTarget): string {
  return t.saveAs || t.file;
}

/**
 * Select the file to download from a manifest plus a precision.
 *
 * Same precedence as model_fetch.sh: an explicit quant, then default_quant, then
 * the first variant. Large models without variants (the MLA-MoE family) use the
 * top-level sources[0].repo plus default_gguf.
 */
export function resolveDownload(man: ModelManifest, quant?: string, packageKey?: string): DownloadTarget | null {
  if (man.backend === "local") return packageAssets(man, quant, packageKey)[0].target;
  if (packageKey) throw new Error(`[WEIGHTS_VARIANT_UNKNOWN] ${man.id}`);
  const variants = man.variants ?? [];
  let v = null as (typeof variants)[number] | null;
  if (variants.length > 0) {
    v = (quant ? variants.find((x) => x.quant === quant) : null) ?? null;
    if (quant && !v) throw new Error(`[WEIGHTS_VARIANT_UNKNOWN] ${man.id} ${quant}`);
    if (!v) {
      const dq = man.default_quant;
      v = (dq ? variants.find((x) => x.quant === dq) : null) ?? variants[0] ?? null;
    }
  }
  const repo = v?.repo ?? man.sources?.[0]?.repo ?? "";
  const file = v?.gguf ?? man.default_gguf ?? "";
  if (!repo || !file) return null;
  const layer = v?.layer_weight_bytes ?? man.layer_weight_bytes ?? 0;
  const shared = v?.shared_weight_bytes ?? man.shared_weight_bytes ?? 0;
  // The hash follows the same precedence as the file it certifies: a selected
  // variant's hash never falls back to the top-level one (that would verify
  // file A against file B's hash and reject a perfectly good download).
  const sha256 = (v ? v.sha256 : man.sha256) ?? "";
  const revision = (v ? v.revision : man.revision) ?? "";
  const parts = (v ? v.parts : man.parts) ?? [];
  // `layer_weight_bytes + shared_weight_bytes` cover the WHOLE model — every
  // split file — because the planner sizes memory off them. `expectBytes`
  // however describes ONE file (`file`, the first part): the Rust side checks
  // each part against its own `bytes` and sums everything back up for the
  // progress denominator. So the first part's size is the whole minus the
  // declared parts — exact, since the manifest generator records file bytes on
  // both sides. Adding partBytes ON TOP of the whole (the code until
  // 2026-08-25) double-counted every split model: DSv4 IQ2_XXS advertised
  // 182 GB of a 91 GB model, and completeness compared part one's 5 MB file
  // against the whole-model figure, so a fully-downloaded split model stayed
  // "not downloaded" forever.
  const partBytes = parts.reduce((n: number, p: SplitPart) => n + (p.bytes ?? 0), 0);
  const whole = layer + shared;
  const expectBytes = partBytes > 0 ? Math.max(0, whole - partBytes) : whole;
  return { repo, file, expectBytes, sha256, revision, parts };
}

/**
 * The vision tower as a download target, or null for a text-only model.
 *
 * A SECOND file, not another part of the weights: parts are the continuation
 * files of one split GGUF that the engine finds by name, whereas the tower is
 * an independent file passed on its own flag (--mmproj). Folding it into
 * `parts` would also corrupt the first part's size, which is computed as
 * "whole minus declared parts".
 *
 * It is quantisation-independent — one tower serves every precision of the
 * model — so this takes no `quant`.
 *
 * It is hash-pinned like the weights and for the same reason (hard constraint
 * #14): it is a file downloaded from the internet that the engine loads into
 * the process serving the user's prompts.
 */
export function resolveMmprojDownload(man: ModelManifest): DownloadTarget | null {
  const mm = man.mmproj;
  if (!mm || !mm.repo || !mm.gguf) return null;
  return {
    repo: mm.repo,
    file: mm.gguf,
    // Prefixed with the model id, because the REMOTE name is not unique: nine
    // models ship `mmproj-F16.gguf`, every one a different file. Under the
    // remote name they share one path, so two vision models can never both be
    // ready and every switch re-downloads up to 900 MB. qwen3.5-27b and
    // qwen3.8-27b are 448 bytes apart, which the `>=` completeness test cannot
    // tell apart at all — only the hash gate catches that one, one step later.
    // The rule itself lives in models.ts: the stored-file list needs the same
    // answer, and two copies of a naming rule is how the file stops being found.
    saveAs: mmprojLocalName(man),
    expectBytes: mm.bytes ?? 0,
    sha256: mm.sha256 ?? "",
    revision: mm.revision ?? "",
    parts: [],
  };
}

/** External drafts are selected by audited variant identity, never model name. */
export function resolveMtpDraftDownload(man: ModelManifest, quant?: string): DownloadTarget | null {
  // Reject an unknown explicit precision even if it has no draft declaration.
  resolveDownload(man, quant);
  if (!requiresMtpDraft(man, quant ?? "")) return null;
  const mtp = man.mtp_draft;
  if (!mtp || !mtp.repo || !mtp.gguf || !mtp.revision || !/^[a-f0-9]{64}$/i.test(mtp.sha256)
      || !(mtp.bytes > 0) || !(mtp.layers > 0) || !(mtp.weight_bytes > 0)
      || !(mtp.kv_bytes_per_token > 0)) {
    throw new Error(`[WEIGHTS_ASSET_INVALID] ${man.id} MTP`);
  }
  const parts = (mtp.parts ?? []).map(p => ({ ...p,
    saveAs: `${man.id}-mtp-${p.file.split(/[\\/]/).pop()}` }));
  const expectBytes = mtp.bytes - parts.reduce((n, p) => n + (p.bytes ?? 0), 0);
  if (expectBytes <= 0 || parts.some(p => !(p.bytes! > 0) || !/^[a-f0-9]{64}$/i.test(p.sha256 ?? ""))) {
    throw new Error(`[WEIGHTS_ASSET_INVALID] ${man.id} MTP parts`);
  }
  return { repo: mtp.repo, file: mtp.gguf, expectBytes,
    sha256: mtp.sha256, revision: mtp.revision, parts, saveAs: mtpDraftLocalName(man) };
}

export type ModelAssetKind = "model" | "vision" | "mtp" | "draft";
export interface ModelAsset {
  kind: ModelAssetKind;
  target: DownloadTarget;
  prepareBytes?: number;
  temporaryBytes?: number;
}

// Resolve the selected profile from the bundled catalog. A precision can
// identify several incompatible packages, including different shard sets.
function packageAssets(man: ModelManifest, quant?: string, packageKey?: string): ModelAsset[] {
  const requested = quant || (packageKey ? "" : man.default_quant);
  const matches = man.variants?.filter(v => v.localProfile && (!requested || v.quant === requested)
    && (!packageKey || v.localProfile.key === packageKey)) ?? [];
  const profile = matches.length === 1 && catalog.profiles.find(p =>
    p.key === matches[0].localProfile?.key && p.quant === matches[0].quant
    && catalog.models[p.family as keyof typeof catalog.models].id === man.id);
  if (!profile) throw new Error(`[WEIGHTS_VARIANT_UNKNOWN] ${man.id} ${packageKey || requested}`);
  const assets: ModelAsset[] = [];
  for (const key of profile.files) {
    const a = catalog.assets[key as keyof typeof catalog.assets];
    const { file, repo, revision, sha256, bytes } = a;
    const names = "remote" in a ? { file: a.remote, saveAs: file } : { file };
    const main = assets[0]?.target;
    // One operation reserves and resumes all numbered main shards. Keep
    // independent sidecars separate even when published in the same repo.
    if (main && main.repo === repo && main.revision === revision
      && /-\d{5}-of-\d{5}\.gguf$/.test(file)) {
      main.parts.push({ ...names, bytes, sha256 });
    } else {
      assets.push({ kind: main ? "draft" : "model",
        target: { ...names, repo, revision, sha256, expectBytes: bytes, parts: [] } });
    }
  }
  const prepare = ("prepare" in profile ? profile.prepare ?? 0 : 0) * 1024 ** 2;
  assets[0].prepareBytes = prepare;
  // Conversion and scratch files share the model volume.
  assets[0].temporaryBytes = 0;
  return assets;
}

/** One selected model is one bundle: the main split set and every dependency. */
export function resolveModelAssets(man: ModelManifest, quant?: string, packageKey?: string): ModelAsset[] {
  if (man.backend === "local") return packageAssets(man, quant, packageKey);
  const main = resolveDownload(man, quant, packageKey);
  if (!main) throw new Error(`[WEIGHTS_ASSET_INVALID] ${man.id}`);
  const assets: ModelAsset[] = [{ kind: "model", target: main }];
  const vision = resolveMmprojDownload(man);
  const mtp = resolveMtpDraftDownload(man, quant);
  if (vision) assets.push({ kind: "vision", target: vision });
  if (mtp) assets.push({ kind: "mtp", target: mtp });
  return assets;
}

export interface LocalModelAsset extends ModelAsset {
  path: string;
  complete: boolean;
  verified: boolean;
  haveBytes: number;
  /** A completed shard cannot offset a missing sibling's download. */
  members?: WeightsState[];
}

type StateReader = typeof weightsState;
async function inspectAsset(asset: ModelAsset, dir: string, read: StateReader): Promise<LocalModelAsset> {
  const t = asset.target;
  const states = [await read(dir, targetLocalName(t), t.expectBytes, t.sha256)];
  for (const p of t.parts) states.push(await read(dir, p.saveAs ?? p.file, p.bytes ?? 0, p.sha256 ?? ""));
  const complete = states.every(s => s.complete);
  return { ...asset, path: complete ? states[0].path : "", complete,
    verified: complete && states.every(s => s.verified),
    haveBytes: states.reduce((n, s) => n + s.have_bytes, 0), members: states };
}

export async function resolveLocalModelAssets(args: {
  modelDir: string; manifest: ModelManifest; quant?: string; packageKey?: string;
}): Promise<LocalModelAsset[]> {
  const assets = resolveModelAssets(args.manifest, args.quant, args.packageKey);
  if (!inTauri() && args.manifest.backend === "local") {
    return assets.map(asset => ({ ...asset, path: "", complete: false, verified: false, haveBytes: 0 }));
  }
  if (!inTauri()) return assets.map(asset => ({ ...asset, path: "(dev-sim)",
    complete: true, verified: true, haveBytes: 0 }));
  const dir = args.modelDir || await defaultModelDir();
  // Preserve the inexpensive legacy tower adoption before the bundle probe.
  await mmprojLocalPath(dir, args.manifest);
  const states: LocalModelAsset[] = [];
  for (const asset of assets) states.push(await inspectAsset(asset, dir, weightsState));
  return states;
}

export async function mtpDraftLocalPath(modelDir: string, man: ModelManifest, quant?: string): Promise<string> {
  const target = resolveMtpDraftDownload(man, quant);
  if (!target) return "";
  const dir = modelDir || await defaultModelDir();
  const state = await inspectAsset({ kind: "mtp", target }, dir, weightsState);
  return state.verified ? state.path : "";
}

/** Shared transaction for download controls and startup. Injectable I/O keeps
 * cancellation, partial files and repair behaviour testable without a webview. */
export async function prepareModelAssets(args: {
  modelDir: string; manifest: ModelManifest; quant?: string; packageKey?: string;
  fetchMissing: "all" | "dependencies" | false;
  cancelled?: () => boolean;
  fetch: (asset: ModelAsset) => Promise<boolean>;
  read?: StateReader;
  verify?: typeof verifyWeights;
}): Promise<LocalModelAsset[]> {
  const read = args.read ?? weightsState;
  const verify = args.verify ?? verifyWeights;
  const assets = resolveModelAssets(args.manifest, args.quant, args.packageKey);
  const dir = args.modelDir || await defaultModelDir();
  const checkCancelled = () => {
    if (args.cancelled?.()) throw new WeightsCancelled("cancelled (model preparation stopped)");
  };
  const result: LocalModelAsset[] = [];
  for (const asset of assets) {
    checkCancelled();
    let state = await inspectAsset(asset, dir, read);
    checkCancelled();
    const canFetch = args.fetchMissing === "all"
      || (args.fetchMissing === "dependencies" && asset.kind !== "model");
    if (!state.verified) {
      const t = asset.target;
      const files = [{ file: targetLocalName(t), sha256: t.sha256, bytes: t.expectBytes },
        ...t.parts.map(p => ({ file: p.saveAs ?? p.file, sha256: p.sha256 ?? "", bytes: p.bytes ?? 0 }))];
      // Verify completed shards before fetching. A conflicting revision
      // must remain intact and requires an explicit user decision.
      for (const f of files) {
        checkCancelled();
        const member = await read(dir, f.file, f.bytes, f.sha256);
        checkCancelled();
        if (!member.complete || member.verified) continue;
        try {
          // One operation id covers every shard so Cancel reaches the active
          // verification even when it is no longer reading the first file.
          await verify({ id: targetLocalName(t), destDir: dir, file: f.file, sha256: f.sha256 });
        } catch (e) {
          checkCancelled();
          throw e;
        }
      }
      state = await inspectAsset(asset, dir, read);
    }
    checkCancelled();
    if (!state.complete || !state.verified) {
      if (!canFetch) throw new Error(`[WEIGHTS_NOT_DOWNLOADED] ${args.manifest.id} ${targetLocalName(asset.target)}`);
      if (!(await args.fetch(asset))) {
        checkCancelled();
        throw new Error(`[WEIGHTS_NOT_DOWNLOADED] ${args.manifest.id} ${targetLocalName(asset.target)}`);
      }
      checkCancelled();
      state = await inspectAsset(asset, dir, read);
    }
    if (!state.complete || !state.verified) {
      throw new Error(`[WEIGHTS_NOT_DOWNLOADED] ${args.manifest.id} ${targetLocalName(asset.target)}`);
    }
    result.push(state);
  }
  // A dependency transfer may take minutes. Recheck earlier files before
  // advertising readiness instead of trusting a snapshot from its beginning.
  for (let i = 0; i < result.length; i++) {
    checkCancelled();
    result[i] = await inspectAsset(result[i], dir, read);
    if (!result[i].verified) throw new Error(`[WEIGHTS_NOT_DOWNLOADED] ${args.manifest.id} ${targetLocalName(result[i].target)}`);
  }
  checkCancelled();
  return result;
}

/**
 * Where this machine's vision tower is, or "" when there is none.
 *
 * PRESENCE, not verification — exactly the rule `resolveLocalWeights` uses for
 * the weights (`needsDownload: !complete`). The hash gate still applies, one
 * step later and in one place: `prepareWeights` verifies the tower before
 * anything is allowed to start (hard constraint #14 is unchanged).
 *
 * ⚠ It used to demand `complete && verified` here too, and that was wrong in a
 * way the user saw immediately: `verified` reads a MARKER the client writes
 * after its own download, never the file itself. A tower that arrived any other
 * way — copied in, fetched by a script — has no marker, so a file sitting right
 * there in the model folder was reported as "needs one more file". Presence and
 * provenance are different questions, and this one is about presence.
 */
export async function mmprojLocalPath(
  modelDir: string,
  man: ModelManifest,
): Promise<string> {
  const t = resolveMmprojDownload(man);
  if (!t) return "";
  try {
    const dir = modelDir || (await defaultModelDir());
    // The local name, not the remote one — see DownloadTarget.saveAs.
    const local = targetLocalName(t);
    let st = await weightsState(dir, local, t.expectBytes, t.sha256);
    // A miss may be a tower this client downloaded under the shared remote
    // name, back when every vision model wrote to that one path. Claim it by
    // rename (marker check only, no hashing — see weights_adopt) so upgrading
    // does not announce that a file sitting in the folder is missing.
    if (!st.complete && local !== t.file) {
      const moved = await invoke<boolean>("weights_adopt", {
        destDir: dir, from: t.file, to: local,
        expectBytes: t.expectBytes, expectSha256: t.sha256,
      }).catch(() => false);
      if (moved) st = await weightsState(dir, local, t.expectBytes, t.sha256);
    }
    return st.complete ? st.path : "";
  } catch {
    // A failed probe is "no tower to offer", never a guessed path.
    return "";
  }
}

export interface WeightsState {
  path: string;
  complete: boolean;
  have_bytes: number;
  partial_bytes?: number;
  /** Passed the SHA-256 gate (or nothing was pinned). `complete && !verified`
   *  means: run verifyWeights before serving this file. */
  verified: boolean;
}

export async function defaultModelDir(): Promise<string> {
  return invoke<string>("weights_default_dir");
}

export async function weightsState(
  destDir: string,
  file: string,
  expectBytes: number,
  expectSha256: string,
): Promise<WeightsState> {
  return invoke<WeightsState>("weights_state", { destDir, file, expectBytes, expectSha256 });
}

/**
 * Verify an already-downloaded file against the manifest hash (the serve-path
 * gate for files that came from model_fetch.sh or predate the gate). Slow on
 * big files — progress arrives on the same weights-fetch channel under `id`.
 * Mismatched existing files remain in place and stop deployment.
 */
export async function verifyWeights(args: {
  id: string;
  destDir: string;
  file: string;
  sha256: string;
}): Promise<void> {
  await invoke("weights_verify", {
    id: args.id,
    destDir: args.destDir,
    file: args.file,
    expectSha256: args.sha256,
  });
}

/**
 * The user stopped this download. Thrown instead of a plain error so callers
 * can tell "you asked me to stop" from "it broke" — the two look identical on
 * the wire (the command rejects either way, because in both cases there are no
 * usable weights and the caller must not carry on), and treating the first as
 * the second is what made the client report **"Download failed — cancelled"**
 * seconds after the user pressed Cancel.
 */
export class WeightsCancelled extends Error {
  constructor(message: string) {
    super(message);
    this.name = "WeightsCancelled";
  }
}

export function isWeightsCancelled(e: unknown): boolean {
  return e instanceof WeightsCancelled;
}

// Transfers are authorized and cancelled by the native deployment job.
// The UI only inspects local inventory and cannot provide a remote source.
/** One logical model on this machine, as found by recursively scanning the
 * configured model folder. Split GGUF parts are grouped into one row. */
export interface StoredWeights {
  /** Primary GGUF path relative to the model folder. */
  file: string;
  /** Every GGUF member present for this row; deleting uses this allow-list. */
  files: string[];
  bytes: number;
  /** An unfinished download or an incomplete split GGUF set. */
  partial: boolean;
}

/** Everything in the model folder, largest first. */
export async function listWeights(destDir: string): Promise<StoredWeights[]> {
  return invoke<StoredWeights[]>("weights_list", { destDir });
}

/** Delete one model's weights (finished file plus any leftover `.part`).
 *  Returns the bytes freed. */
export async function deleteWeights(destDir: string, files: string[]): Promise<number> {
  return invoke<number>("weights_delete", { destDir, files });
}

/**
 * "Where is this machine's copy of the weights" -- called by the startup flow.
 *
 * This is what B2 fixed. The client used to pass **an empty string** to the
 * engine in every case, and on the engine side an empty string takes the mock
 * branch -- which no longer falls back automatically (worker_main.c requires
 * IDLETOKEN_ALLOW_MOCK). So a freshly installed client was guaranteed to fail to
 * load once a model was selected.
 *
 * There is no "weights source" setting any more (2026-08-13): this one function
 * IS the policy, and it has three real paths, in order:
 *   1. A complete local copy already exists (downloaded by the script, or
 *      finished last time) -> use it directly.
 *   2. Joining someone else's cluster -> still pass an empty string and let the
 *      coordinator's shard service feed the layers (an existing capability; this
 *      path was always correct, it was just the only one).
 *   3. Acting as the coordinator, or running standalone -> the weights must be
 *      downloaded first, and the caller initiates that.
 */
export async function resolveLocalWeights(args: {
  modelDir: string;
  manifest: ModelManifest;
  quant?: string;
  packageKey?: string;
}): Promise<{
  path: string;
  needsDownload: boolean;
  target: DownloadTarget | null;
  /** Bytes of an unfinished copy already on disk (the `.part`). The next
   *  attempt resumes from here, so the UI can say so instead of implying the
   *  whole file has to come down again. 0 = nothing to resume. */
  haveBytes: number;
  /** Complete on disk but never checked against the manifest hash (script
   *  download, or a client from before the gate). The serve path must run
   *  verifyWeights first — using the file anyway would make the hash in the
   *  manifest decorative. */
  needsVerify: boolean;
}> {
  if (args.manifest.backend === "local") {
    const assets = await resolveLocalModelAssets(args);
    const complete = assets.every(a => a.complete);
    return {
      target: assets[0].target, path: complete ? assets[0].path : "",
      needsDownload: !complete, needsVerify: complete && assets.some(a => !a.verified),
      haveBytes: complete ? 0 : assets.reduce((n, a) => n + a.haveBytes, 0),
    };
  }
  // Browser dev build: no engine, no filesystem, so every call below throws on
  // the missing Tauri bridge — which blocked "run on this machine alone", a
  // headline mode, from being reachable in the dev sim at all. Report the
  // weights as present. inTauri() is false ONLY under `vite dev`/`preview`;
  // the packaged app always takes the real path below.
  if (!inTauri()) return { path: "(dev-sim)", needsDownload: false, target: null, haveBytes: 0, needsVerify: false };
  const target = resolveDownload(args.manifest, args.quant, args.packageKey);
  if (!target) return { path: "", needsDownload: false, target: null, haveBytes: 0, needsVerify: false };
  const dir = args.modelDir || (await defaultModelDir());
  // Every file of a split model must be present — llama.cpp opens part 1 and
  // finds the rest by name in the same directory, so "part 1 exists" alone
  // says nothing. Checked file by file because that is the granularity the
  // engine side works at: each part has its own bytes, hash, and marker.
  const st = await weightsState(dir, targetLocalName(target), target.expectBytes, target.sha256);
  const states = [st];
  for (const p of target.parts) {
    states.push(await weightsState(dir, p.saveAs ?? p.file, p.bytes ?? 0, p.sha256 ?? ""));
  }
  const complete = states.every((s) => s.complete);
  return {
    path: complete ? st.path : "",
    needsDownload: !complete,
    target,
    haveBytes: complete ? 0 : states.reduce((n, s) => n + s.have_bytes, 0),
    needsVerify: complete && states.some((s) => !s.verified),
  };
}
