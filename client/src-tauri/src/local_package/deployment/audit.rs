//! Last local deployment decision. Write-only diagnostics, never an input
//! to admission, performance comparison, installation recovery or telemetry.
use super::{distribution, execution, planning, Choice, Intent};
use serde::Serialize;
use serde_json::{json, Value};
use std::sync::Mutex;

const MAX_ROWS: usize = 64;

#[derive(Default)]
pub(super) struct Reasons {
    pub rejected: Vec<(String, String)>,
    pub evidence: Vec<(String, String)>,
    pub metadata_gap_bytes: Option<u64>,
}

fn rejection(raw: &str) -> &'static str {
    // Discard arbitrary text from legacy planners and adapter exceptions.
    const CODES: &[&str] = &[
        "SELECTION_CANCELLED",
        "INTENT_MISMATCH",
        "PRECISION_MISMATCH",
        "MODEL_MISMATCH",
        "DEVICE_MISMATCH",
        "CONTEXT_UNSUPPORTED",
        "PLAN_DIAGNOSTIC",
        "PLAN_INVALID",
        "PLAN_TIMEOUT",
        "PLAN_INCOMPLETE",
        "PLAN_MISMATCH",
        "MUSE_PLAN_MISMATCH",
        "DEEPSEEK_PLAN_MISMATCH",
        "PLANNER_UNAVAILABLE",
        "MEMORY_PLAN_MISSING",
        "NATIVE_PARTIAL_FIT_DSPARK",
        "FEATURE_UNAVAILABLE",
        "RESOURCE_INSUFFICIENT",
        "PREFLIGHT_INVALID",
        "WEIGHTS_INCOMPLETE",
        "EVIDENCE_FEATURE_MISMATCH",
        "EVIDENCE_QUALITY_MISSING",
        "EVIDENCE_QUALITY_FAILED",
        "EVIDENCE_QUALITY_MISMATCH",
        "EVIDENCE_INCOMPLETE",
        "EVIDENCE_UNSTABLE",
        "UPGRADE_DEFERRED",
    ];
    CODES
        .iter()
        .copied()
        .find(|&s| s == raw)
        .unwrap_or_else(|| execution::classify(raw))
}

fn evidence(basis: &str) -> &'static str {
    const BASES: &[&str] = &[
        "heuristic:catalog",
        "heuristic:confidence",
        "heuristic:cross-model",
        "heuristic:download",
        "heuristic:fallback",
        "heuristic:headroom",
        "heuristic:only",
        "heuristic:paired-hint",
        "heuristic:placement",
        "heuristic:rechecked",
        "heuristic:resident-experts",
        "heuristic:tier",
        "history:build",
        "history:last-good",
        "history:model",
        "review:component",
        "review:fix",
        "reviewed:fix",
    ];
    if basis.starts_with("measured:research:") {
        "measured:research"
    } else if basis.starts_with("measured:production:") {
        "measured:production"
    } else if basis.starts_with("measured:") {
        "measured"
    } else {
        BASES
            .iter()
            .copied()
            .find(|&s| s == basis)
            .unwrap_or("unspecified")
    }
}

fn digest(input: &str) -> Option<&str> {
    (input.len() == 64
        && input
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()))
    .then_some(input)
}

fn name(input: &str) -> Option<&str> {
    super::super::identifier(input).then_some(input)
}

fn summary(rows: &[(String, String)]) -> Value {
    let selected: Vec<_> = rows
        .iter()
        .take(MAX_ROWS)
        .map(|(key, reason)| (name(key), rejection(reason)))
        .collect();
    json!({"count":rows.len(), "rows":selected})
}

fn receipt(choice: &Choice) -> Value {
    let (program, runtime, device) = choice.audit_digests();
    let row = &choice.plan;
    json!({
        "package":name(&choice.key), "model":name(&choice.model_id), "precision":name(&choice.quant),
        "basis":evidence(&choice.basis), "binding":digest(&choice.binding_digest),
        "program":digest(program), "runtime":digest(runtime), "device":digest(device),
        "weights":digest(&choice.weights_digest),
        "configuration":row["configurationSha256"].as_str().and_then(digest),
        "placement":row["placementSha256"].as_str().and_then(digest),
        "estimate":row["status"] == "estimated",
        "gpuBytes":row["gpuBytes"].as_u64(), "ramBytes":row["ramBytes"].as_u64(),
        "ssdBytes":row["ssdBytes"].as_u64(), "tableDiskBytes":row["tableDiskBytes"].as_u64(),
        "expertDiskBytes":row["expertDiskBytes"].as_u64()
    })
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Decision {
    schema: u8,
    job: u64,
    catalog: String,
    context: u32,
    automatic_choice: bool,
    attempts: Vec<Value>,
}

impl Decision {
    pub fn new(job: u64, catalog: &str, intent: &Intent) -> Self {
        Self {
            schema: 1,
            job,
            catalog: digest(catalog).unwrap_or("bundled").to_owned(),
            context: intent.ctx_tokens,
            automatic_choice: intent.automatic_choice(),
            attempts: Vec::new(),
        }
    }

    pub fn assessed(&mut self, reasons: &Reasons, ranked: Option<&planning::Ranked>) {
        let choices = ranked.map_or(&[][..], |r| r.choices.as_slice());
        let priority: Vec<_> = choices
            .iter()
            .take(MAX_ROWS)
            .map(|c| (name(&c.key), evidence(&c.basis)))
            .collect();
        self.attempts.push(json!({
            "eligible": choices.len(), "priority":priority,
            "metadataGapBytes":reasons.metadata_gap_bytes,
            "rejected":summary(&reasons.rejected), "excludedEvidence":summary(&reasons.evidence),
        }));
    }

    pub fn selected(&mut self, choice: &Choice, cost: &planning::Cost) {
        if let Some(item) = self.attempts.last_mut() {
            item["initial"] = receipt(choice);
            item["modelBytes"] = cost.model.remaining.into();
            item["componentBytes"] = cost.component.remaining.into();
            item["prepareBytes"] = cost.prepare_bytes.into();
            item["gap"] = cost.gap.total().into();
        }
    }

    // Snapshot the bounded phase before process cleanup. A failed native
    // review can leave only the original preview in the choice receipt.
    pub fn failed_at(&mut self, report: &super::Report, attempt: u64) {
        if self.job == report.job_id && attempt == report.attempt_id {
            if let Some(item) = self.attempts.last_mut() {
                item["failedAt"] = json!(report.phase);
            }
        }
    }

    pub fn memory_reprobe(&mut self) {
        if let Some(item) = self.attempts.last_mut() {
            item["recheckedMemory"] = true.into();
        }
    }

    pub fn save(
        &mut self,
        journal: &Mutex<distribution::Installation>,
        attempt: u64,
        choice: Option<&Choice>,
        error: Option<&str>,
    ) {
        if let Some(item) = self.attempts.last_mut() {
            item["attempt"] = attempt.into();
            if let Some(c) = choice {
                item["review"] = receipt(c);
            }
            item["result"] = match (error, choice) {
                (Some(reason), _) => rejection(reason),
                (None, Some(_)) => "READY",
                (None, None) => "PREPARING",
            }
            .into();
        }
        // Failure to persist diagnostics must not affect the integrity or
        // availability of the separate transactional history.
        if let (Ok(bytes), Ok(install)) = (serde_json::to_vec(self), journal.lock()) {
            let _ = install.save_decision(&bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagnostic_fields_cannot_contain_free_text_or_arbitrary_paths() {
        let secret = "untrusted-private-credential";
        for raw in [
            format!("/{secret}"),
            format!("https://test.invalid/{secret}"),
        ] {
            assert!(name(&raw).is_none());
            assert!(digest(&raw).is_none());
            let rows = vec![(raw.clone(), raw.clone()); 512];
            let result = summary(&rows);
            assert_eq!(result["count"], 512);
            assert_eq!(result["rows"].as_array().unwrap().len(), MAX_ROWS);
            assert!(!result.to_string().contains(secret));
            assert_eq!(
                evidence(&format!("measured:research:{raw}")),
                "measured:research"
            );
            assert_eq!(evidence(&raw), "unspecified");
        }
        assert_eq!(
            rejection("EVIDENCE_QUALITY_FAILED"),
            "EVIDENCE_QUALITY_FAILED"
        );
        assert_eq!(rejection("DRIVER_TOO_OLD"), "DRIVER_UPDATE_REQUIRED");
        assert_eq!(rejection("PLAN_DIAGNOSTIC"), "PLAN_DIAGNOSTIC");
        assert_eq!(rejection("PLAN_DIAGNOSTIC.private"), "LOCAL_NOT_READY");
        assert_eq!(rejection("MEMORY_PLAN_MISSING"), "MEMORY_PLAN_MISSING");
    }
}
