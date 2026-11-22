// Weight presence + download control for one exact model+precision. The host
// renders it with the selected model, never once per deployment choice: a
// single GGUF transfer must look like one job.
import { useI18n } from "./i18n";
import { fmtBytes } from "./format";

export interface WeightsInfo {
  needs: boolean;
  path: string;
  /** Changes after each completed disk probe. Consumers that cache model-file
   *  inspection must include this generation: a repaired GGUF can keep the
   *  same path while its verified contents change underneath that cache. */
  probeRevision?: number;
  dl: {
    have: number;
    total: number;
    note?: string;
    phase?: "probing" | "downloading" | "verifying";
    phaseHave?: number;
    phaseTotal?: number;
    part?: number;
    parts?: number;
  } | null;
  /** Bytes of an unfinished copy on disk; the next attempt resumes from it. */
  partialBytes: number;
  /** Why the last attempt stopped. A footnote on the "not here yet" row — not
   *  a state of its own. */
  lastError: string | null;
  /** The vision tower is missing while the WEIGHTS are present.
   *
   *  A separate flag rather than folding into `needs`, because the two say
   *  different things and `needs` owns the sentence "not in the model folder
   *  yet". Folding them (2026-09-14, first cut of the vision work) made a
   *  machine that HAD the model report that it did not — the user's own words:
   *  "明明有,但却说没有". The model is there; one extra file is not. */
  visionNeeds?: boolean;
  /** A required model dependency is absent (vision or an audited MTP draft). */
  assetsNeed?: boolean;
  /** All relevant files exist, but at least one needs integrity verification. */
  needsVerify?: boolean;
  onDownload: () => void;
  onCancel: () => void;
}

/**
 * Three states, and the button says what pressing it DOES in each:
 *   downloading -> progress + Cancel
 *   missing     -> what is missing (or how much is already here) + Download
 *   present     -> "ready", no button
 *
 * There is deliberately no "failed" state (2026-08-13). A download that did not
 * finish leaves the machine exactly where it was — without the weights — and
 * that is one situation, not two. Announcing "Download failed" instead made a
 * dead end out of it: the row stopped offering the thing that fixes it and had
 * to be cleared first, and the sentence was misleading anyway, because what is
 * on disk is kept and the next attempt continues from there. The reason for the
 * last failure rides along as a quiet note, so a download that keeps dying is
 * still diagnosable.
 *
 * `idle="hide"` suppresses the plain resting "not downloaded yet" case when a
 * host only needs live progress, while still surfacing a partial copy or the
 * reason the last attempt stopped.
 */
export default function WeightsRow(props: { w: WeightsInfo; idle?: "hide" | "show" }) {
  // tErr: notes and failure reasons from the Rust download path carry a
  // "[CODE] detail" prefix and render localized; anything else passes through.
  const { t, tErr } = useI18n();
  const d = props.w.dl;
  // Some hosts put this inside a clickable model row. Do not let Download or
  // Cancel also trigger the row's selection action.
  const stop = (e: React.MouseEvent) => e.preventDefault();

  if (d) {
    const pct = d.total > 0 ? Math.min(100, Math.round((d.have / d.total) * 100)) : 0;
    const verifying = d.phase === "verifying"
      && d.phaseHave !== undefined && d.phaseTotal !== undefined;
    const phaseMessage = verifying
      ? t(d.parts && d.parts > 1 ? "weights.verifyingPart" : "weights.verifying", {
          part: d.part ?? 1,
          parts: d.parts ?? 1,
          have: fmtBytes(d.phaseHave ?? 0),
          total: fmtBytes(d.phaseTotal ?? 0),
        })
      : d.note ? tErr(d.note) : "";
    return (
      <span className="wrow" onClick={stop}>
        <span className="wrow__bar"><i style={{ width: `${pct}%` }} /></span>
        <span className="wrow__msg">
          {fmtBytes(d.have)}{d.total > 0 ? ` / ${fmtBytes(d.total)}` : ""}
          {phaseMessage ? ` · ${phaseMessage}` : ""}
        </span>
        <button className="linkbtn" onClick={props.w.onCancel}>{t("weights.cancel")}</button>
      </span>
    );
  }
  if (props.w.needs) {
    // A host may hide the resting state — but not when there is something to
    // say about it. A partial copy and a failed attempt both need a visible way
    // to continue.
    const partial = props.w.partialBytes > 0;
    if (props.idle === "hide" && !partial && !props.w.lastError) return null;
    return (
      <span className="wrow" onClick={stop}>
        {/* The row is one ellipsised line, so a long reason gets cut — the
            tooltip is where the whole sentence lives. */}
        <span className="wrow__msg" title={props.w.lastError ? tErr(props.w.lastError) : undefined}>
          {partial ? t("weights.partial", { have: fmtBytes(props.w.partialBytes) }) : t("weights.needed")}
          {/* Why the last one stopped, in the same muted voice as the rest of
              the row. Not red, not a headline: it is context for the button,
              not a verdict on the machine. */}
          {props.w.lastError ? (
            <span className="wrow__note"> · {t("weights.lastStop", { why: tErr(props.w.lastError) })}</span>
          ) : null}
        </span>
        <button className="linkbtn" onClick={props.w.onDownload}>
          {partial ? t("weights.resume") : t("weights.download")}
        </button>
      </span>
    );
  }
  // Weights present, tower absent. Deliberately AFTER the `needs` branch: when
  // both are missing the weights are the bigger, more important download and
  // one row cannot lead with both.
  if (props.w.assetsNeed || props.w.visionNeeds || props.w.needsVerify) {
    // Deliberately NOT hidden by `idle="hide"`. That flag suppresses the
    // RESTING states — "ready", "not downloaded yet" — on hosts that only want
    // live progress. A missing tower is not a resting state: it is the only
    // place the user is told a file is needed and the only control that
    // fetches it. Hiding it here left the row blank and the download
    // unreachable (caught on the real client, 2026-09-14).
    return (
      <span className="wrow" onClick={stop}>
        <span className="wrow__msg" title={props.w.lastError ? tErr(props.w.lastError) : undefined}>
          {t(props.w.assetsNeed ? "weights.assetsNeeded" : props.w.visionNeeds
            ? "weights.visionNeeded" : "weights.verifyNeeded")}
          {props.w.lastError ? <span className="wrow__note"> · {t("weights.lastStop", { why: tErr(props.w.lastError) })}</span> : null}
        </span>
        <button className="linkbtn" onClick={props.w.onDownload}>
          {t(props.w.needsVerify && !props.w.assetsNeed && !props.w.visionNeeds ? "weights.verify" : "weights.complete")}
        </button>
      </span>
    );
  }
  if (props.idle === "hide") return null;
  return <span className="wrow wrow--ok">{t("weights.ready")}</span>;
}
