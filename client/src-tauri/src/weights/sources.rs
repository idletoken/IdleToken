//! Download routes for catalogued model data. Endpoints and redirect domains
//! are fixed by the binary. Revisions and file hashes belong to the catalog.
use super::{response_range, transfer_io_with_timeout};
use reqwest::{header, redirect, Client, Response, Url};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const HUGGING_FACE: &str = "https://huggingface.co";
const HF_MIRROR: &str = "https://hf-mirror.com";
const MODELSCOPE: &str = "https://modelscope.cn";
const BAD_RANGE: &str = "[WEIGHTS_BAD_RANGE] Source range or size changed. Partial file preserved.";
const CANCELLED: &str = "cancelled (partial file preserved)";

// A host-owned deployment attempt is the only caller allowed to fetch weights.
// The origin order is fixed, including at either side of 10 GB.
pub(super) fn download_endpoints() -> Vec<String> {
    [HUGGING_FACE, HF_MIRROR, MODELSCOPE]
        .map(String::from)
        .into()
}

fn allowed_redirect(url: &Url, endpoint: &str) -> bool {
    if url.scheme() != "https"
        || url.port_or_known_default() != Some(443)
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return false;
    }
    let host = url.host_str().unwrap_or_default();
    if endpoint == MODELSCOPE {
        host == "modelscope.cn"
            || host
                .strip_prefix("cdn-lfs-cn-")
                .and_then(|s| s.strip_suffix(".modelscope.cn"))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    } else {
        host == "huggingface.co"
            || host.ends_with(".huggingface.co")
            || host.ends_with(".hf.co")
            || (endpoint == HF_MIRROR
                && (host == "hf-mirror.com" || host.ends_with(".hf-mirror.com")))
    }
}

fn client(endpoint: &str) -> Result<Client, String> {
    let modelscope = endpoint == MODELSCOPE;
    let endpoint = endpoint.to_owned();
    let mut builder = Client::builder()
        .user_agent(concat!("IdleToken/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(12))
        .referer(false)
        .redirect(redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() < 5 && allowed_redirect(attempt.url(), &endpoint) {
                attempt.follow()
            } else {
                // Do not log signed redirect URLs, even on failure.
                attempt.stop()
            }
        }));
    if modelscope {
        builder = builder.no_proxy().https_only(true);
    }
    builder
        .build()
        .map_err(|_| "[WEIGHTS_NO_SOURCE] Cannot initialize download".into())
}

fn modelscope_url(repo: &str, revision: &str, file: &str) -> Result<Url, String> {
    let mut url = Url::parse(&format!("{MODELSCOPE}/api/v1/models/{repo}/repo"))
        .map_err(|_| "[WEIGHTS_ASSET_INVALID] Invalid repository")?;
    url.query_pairs_mut()
        .append_pair("Revision", revision)
        .append_pair("FilePath", file);
    Ok(url)
}

// ModelScope serves some small, non-LFS JSON files on the API host with
// HTTP 200 *and* the requested Content-Range. Never interpret a bare 200
// as an instruction to discard a saved prefix.
fn valid_response(response: &Response, offset: u64, size: u64, modelscope: bool) -> bool {
    let headers = response.headers();
    if headers
        .get_all(header::CONTENT_ENCODING)
        .iter()
        .any(|v| !v.as_bytes().eq_ignore_ascii_case(b"identity"))
    {
        return false;
    }
    let status = response.status().as_u16();
    let length = response.content_length();
    if status == 200 && !headers.contains_key(header::CONTENT_RANGE) {
        return offset == 0 && length.map_or(true, |n| n == size);
    }
    let api_slice = status == 200
        && modelscope
        && response.url().host_str() == Some("modelscope.cn")
        && length == Some(size - offset);
    (status == 206 || api_slice)
        && headers.get_all(header::CONTENT_RANGE).iter().count() == 1
        && response_range(headers, length) == Some((offset, size - 1, size))
}

pub(super) struct Transfer {
    pub endpoint: String,
    pub response: Response,
}

/// The catalog already pins an exact length. Use the real GET as the probe,
/// read no unverified response body, and try sources strictly in order.
/// The deployment job owns the retry budget and checks cancellation first.
pub(super) fn open(
    repo: &str,
    file: &str,
    revision: &str,
    size: u64,
    offset: u64,
    endpoints: &[String],
    cancel: &AtomicBool,
) -> Result<Transfer, String> {
    if offset >= size {
        return Err(BAD_RANGE.into());
    }
    let mut bad_range = false;
    let mut transient = false;
    for endpoint in endpoints {
        if cancel.load(Ordering::SeqCst) {
            return Err(CANCELLED.into());
        }
        let is_ms = endpoint == MODELSCOPE;
        let url = if is_ms {
            let Some(pin) = crate::local_package::modelscope_revision(repo, revision) else {
                continue;
            };
            modelscope_url(repo, &pin, file)?
        } else {
            Url::parse(&format!(
                "{}/{repo}/resolve/{revision}/{file}",
                endpoint.trim_end_matches('/')
            ))
            .map_err(|_| "[WEIGHTS_ASSET_INVALID] Invalid repository")?
        };
        let mut request = client(endpoint)?
            .get(url)
            .header(header::ACCEPT_ENCODING, "identity");
        if offset > 0 {
            let range = if is_ms {
                format!("bytes={offset}-{}", size - 1)
            } else {
                format!("bytes={offset}-")
            };
            request = request.header(header::RANGE, range);
        }
        let result = transfer_io_with_timeout(cancel, request.send(), Duration::from_secs(25));
        if cancel.load(Ordering::SeqCst) {
            return Err(CANCELLED.into());
        }
        let Ok(response) = result else {
            transient = true;
            continue;
        };
        #[cfg(test)]
        if is_ms {
            // Keep temporary signatures, paths and peer addresses out of
            // logs. The address family is sufficient to diagnose a CDN hop.
            let family = response.remote_addr().map_or("unknown", |addr| {
                if addr.is_ipv4() {
                    "IPv4"
                } else {
                    "IPv6"
                }
            });
            eprintln!("ModelScope {family} HTTP {}", response.status().as_u16());
        }
        if !matches!(response.status().as_u16(), 200 | 206) {
            transient |= response.status().is_server_error()
                || matches!(response.status().as_u16(), 408 | 429);
            continue;
        }
        if valid_response(&response, offset, size, is_ms) {
            return Ok(Transfer {
                endpoint: endpoint.to_owned(),
                response,
            });
        }
        bad_range = true;
    }
    if cancel.load(Ordering::SeqCst) {
        Err(CANCELLED.into())
    } else if bad_range {
        Err(BAD_RANGE.into())
    } else if transient {
        Err("[WEIGHTS_DOWNLOAD_INTERRUPTED] Source is temporarily unreachable.".into())
    } else {
        Err("[WEIGHTS_NO_SOURCE] No source available. Partial file preserved.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{fetch_inner, marker_matches, part_of, transfer_io};
    use serde_json::Value;

    #[test]
    fn deployment_uses_hf_mirror_and_pinned_modelscope_in_order() {
        assert_eq!(download_endpoints(), [HUGGING_FACE, HF_MIRROR, MODELSCOPE]);
        let a = crate::local_package::asset("Flash-Next-DFlash2-config.json").unwrap();
        assert!(open(
            &a.repo,
            a.remote.as_deref().unwrap(),
            &a.revision,
            a.bytes,
            0,
            &[],
            &AtomicBool::new(false)
        )
        .err()
        .unwrap()
        .starts_with("[WEIGHTS_NO_SOURCE]"));
    }

    #[test]
    fn catalog_routes_cover_all_four_families_and_isolate_the_old_volta_revision() {
        let data: Value =
            serde_json::from_str(include_str!("../../../local-engine/catalog.json")).unwrap();
        let assets = data["assets"].as_object().unwrap();
        let mut covered = std::collections::BTreeSet::new();
        for p in data["profiles"].as_array().unwrap() {
            for key in p["files"].as_array().unwrap() {
                let name = key.as_str().unwrap();
                let a = &assets[name];
                let repo = a["repo"].as_str().unwrap();
                let rev = a["revision"].as_str().unwrap();
                let scope = crate::local_package::modelscope_revision(repo, rev);
                if name == "qwen_volta_nv" {
                    assert!(scope.is_none());
                    assert!(open(
                        repo,
                        a["remote"].as_str().unwrap(),
                        rev,
                        a["bytes"].as_u64().unwrap(),
                        0,
                        &[],
                        &AtomicBool::new(false)
                    )
                    .err()
                    .unwrap()
                    .starts_with("[WEIGHTS_NO_SOURCE]"));
                    continue;
                }
                let pin = scope.unwrap_or_else(|| panic!("unmapped {name}"));
                assert!(super::super::pinned(&pin, 40));
                let file = a["remote"].as_str().unwrap_or(a["file"].as_str().unwrap());
                let url = modelscope_url(repo, &pin, file).unwrap();
                assert_eq!(url.host_str(), Some("modelscope.cn"));
                assert_eq!(url.path(), format!("/api/v1/models/{repo}/repo"));
                assert_eq!(
                    url.query_pairs().collect::<Vec<_>>(),
                    [
                        ("Revision".into(), pin.into()),
                        ("FilePath".into(), file.into())
                    ]
                );
                covered.insert(p["family"].as_str().unwrap());
            }
        }
        assert_eq!(covered.len(), 4);
    }

    #[test]
    fn redirects_cannot_switch_sources_or_disclose_signed_parameters() {
        let mirror = Url::parse("https://hf-mirror.com/asset").unwrap();
        assert!(!allowed_redirect(&mirror, HUGGING_FACE));
        assert!(allowed_redirect(&mirror, HF_MIRROR));
        let cdn = Url::parse("https://cas-bridge.xethub.hf.co/asset").unwrap();
        assert!(allowed_redirect(&cdn, HUGGING_FACE));
        assert!(allowed_redirect(&cdn, HF_MIRROR));
        let ok = |s: &str| allowed_redirect(&Url::parse(s).unwrap(), MODELSCOPE);
        assert!(ok("https://cdn-lfs-cn-1.modelscope.cn/x"));
        for url in [
            "https://modelscope.cn.invalid/x",
            "https://cdn-lfs-us-1.modelscope.cn/x",
            "https://cdn-lfs-cn-.modelscope.cn/x",
            "http://modelscope.cn/x",
            "https://huggingface.co/x",
            "https://user:pass@modelscope.cn/x",
            "https://modelscope.cn:444/x",
            "https://127.0.0.1/x",
        ] {
            assert!(!ok(url), "{url}");
        }
    }

    #[test]
    #[ignore = "live ModelScope check: two tail bytes per family and a tiny pinned configuration"]
    fn live_modelscope_ranges_and_small_file_resume() {
        let only_scope = [MODELSCOPE.to_owned()];
        let data: Value =
            serde_json::from_str(include_str!("../../../local-engine/catalog.json")).unwrap();
        let cancel = AtomicBool::new(false);
        for key in [
            "qwen_stq300",
            "muse_draft",
            "sf_gsq-rco-iq3_s_1",
            "sd_gsq-rco-iq1_s_3",
        ] {
            let a = &data["assets"][key];
            let size = a["bytes"].as_u64().unwrap();
            let file = a["remote"].as_str().unwrap_or(a["file"].as_str().unwrap());
            let stream = open(
                a["repo"].as_str().unwrap(),
                file,
                a["revision"].as_str().unwrap(),
                size,
                size - 2,
                &only_scope,
                &cancel,
            )
            .unwrap_or_else(|err| panic!("{key}: {err}"));
            assert_eq!(stream.endpoint, MODELSCOPE);
            assert_eq!(stream.response.status(), 206);
            assert_eq!(stream.response.content_length(), Some(2));
            assert_eq!(
                transfer_io(&cancel, stream.response.bytes()).unwrap().len(),
                2
            );
        }
        let dir = tempfile::tempdir().unwrap();
        let a = crate::local_package::asset("Flash-Next-DFlash2-config.json").unwrap();
        assert_eq!(a.bytes, 1236);
        let target = dir.path().join(&a.file);
        let file = a.remote.as_deref().unwrap();
        let first = open(&a.repo, file, &a.revision, a.bytes, 0, &only_scope, &cancel).unwrap();
        assert_eq!(first.response.content_length(), Some(a.bytes));
        let data = transfer_io(&cancel, first.response.bytes()).unwrap();
        std::fs::write(part_of(&target), &data[..618]).unwrap();
        fetch_inner(
            &a.file,
            &a.repo,
            file,
            &a.file,
            dir.path().to_str().unwrap(),
            a.bytes,
            &a.sha256,
            &a.revision,
            &only_scope,
            &cancel,
            &|_| {},
        )
        .unwrap();
        assert!(marker_matches(&target, &a.sha256));
        assert!(!part_of(&target).exists());
    }
}
