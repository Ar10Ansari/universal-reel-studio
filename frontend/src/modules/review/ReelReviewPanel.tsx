import { useEffect, useState } from "react";
import type {
  ApprovalStatus,
  CreativeQCReport,
  EditDecisionPlan,
  QCReport,
  RenderArtifact,
  RevisionSnapshot,
} from "@/shared/types/studio";

export interface TargetedRevisionInput {
  feedback_text: string;
  pacing_delta?: string;
  graphics_intensity?: string;
  color_grade_override?: string | null;
  hook_text_override?: string | null;
  preserve_timeline?: boolean;
  music_only?: boolean;
}

interface ReelReviewPanelProps {
  projectId: string | null;
  plans: EditDecisionPlan[];
  artifacts: RenderArtifact[];
  qcReports: Record<string, QCReport>;
  creativeQcReports?: Record<string, CreativeQCReport>;
  revisions?: RevisionSnapshot[];
  resolveStatus?: { available: boolean; note: string } | null;
  busy: boolean;
  onReview: (reelId: string, status: ApprovalStatus, feedback: string) => Promise<void>;
  onRevise: (reelId: string, payload: TargetedRevisionInput) => Promise<void>;
}

export function ReelReviewPanel({
  projectId,
  plans,
  artifacts,
  qcReports,
  creativeQcReports = {},
  revisions = [],
  resolveStatus = null,
  busy,
  onReview,
  onRevise,
}: ReelReviewPanelProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedRev, setSelectedRev] = useState<number | null>(null);
  const [showSafeZones, setShowSafeZones] = useState(true);
  const [feedbackText, setFeedbackText] = useState("");
  const [pacingDelta, setPacingDelta] = useState("keep");
  const [graphicsIntensity, setGraphicsIntensity] = useState("");
  const [colorGradeOverride, setColorGradeOverride] = useState("");
  const [hookTextOverride, setHookTextOverride] = useState("");
  const [preserveTimeline, setPreserveTimeline] = useState(true);
  const [musicOnly, setMusicOnly] = useState(false);

  const activePlan = plans.find((p) => p.reel_id === selectedId) ?? plans[0] ?? null;
  useEffect(() => {
    setSelectedRev(null);
  }, [activePlan?.reel_id, activePlan?.revision]);

  if (!projectId || !activePlan) {
    return (
      <section className="panel empty-state">
        <h2>3. Manual Preview, Technical &amp; Creative QC Gate</h2>
        <p className="muted">
          Rendered 1080×1920 vertical Reel, storyboard inspection, revision history, and separated
          Technical + Creative QC reports appear here for manual approval.
        </p>
      </section>
    );
  }

  const activeArt = artifacts.find((a) => a.reel_id === activePlan.reel_id);
  const activeQc = qcReports[activePlan.reel_id];
  const activeCreativeQc = creativeQcReports[activePlan.reel_id];
  const reelRevisions = revisions.filter((r) => r.reel_id === activePlan.reel_id);
  const displayRev = selectedRev ?? activePlan.revision;
  const revQuery = selectedRev !== null ? `revision=${selectedRev}&rev=${displayRev}` : `rev=${displayRev}`;
  const selectedSnap = reelRevisions.find((r) => r.revision === displayRev) ?? null;

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2>3. Manual Preview, Technical &amp; Creative QC Gate</h2>
          {resolveStatus && <p className="subtitle-sm">{resolveStatus.note}</p>}
        </div>
        <label className="checkbox-inline">
          <input
            type="checkbox"
            checked={showSafeZones}
            onChange={(e) => setShowSafeZones(e.target.checked)}
          />
          <span>Show 9:16 Safe Zones</span>
        </label>
      </div>

      <div className="reel-tabs">
        {plans.map((p) => {
          const art = artifacts.find((a) => a.reel_id === p.reel_id);
          return (
            <button
              key={p.reel_id}
              type="button"
              className={`chip ${p.reel_id === activePlan.reel_id ? "active" : ""}`}
              onClick={() => setSelectedId(p.reel_id)}
            >
              {plans.length === 1 ? "Single Perfected Edit" : p.reel_id} (rev {p.revision}) ·{" "}
              {art?.approval_status ?? "planned"}
            </button>
          );
        })}
      </div>

      {reelRevisions.length > 0 && (
        <div className="revision-strip">
          <span className="stat-label">Revision History:</span>
          {reelRevisions.map((snap) => (
            <button
              key={snap.revision}
              type="button"
              className={`chip ${displayRev === snap.revision ? "active" : ""}`}
              onClick={() => setSelectedRev(snap.revision)}
            >
              rev {snap.revision} · Creative {Math.round(snap.creative_score * 100)}%{" "}
              {snap.creative_passed ? "✓" : "!"}
            </button>
          ))}
        </div>
      )}

      {selectedSnap && selectedSnap.summary_note && (
        <p className="revision-note">
          <strong>Revision {selectedSnap.revision} Log:</strong> {selectedSnap.summary_note}
        </p>
      )}

      <div className="review-layout">
        <div className="preview-stage">
          <div className="phone-frame">
            <video
              key={`${activePlan.reel_id}-${displayRev}`}
              controls
              poster={`/api/projects/${projectId}/media/${activePlan.reel_id}/thumbnail?${revQuery}`}
              src={`/api/projects/${projectId}/media/${activePlan.reel_id}/video?${revQuery}`}
            />
            {showSafeZones && (
              <div className="safe-zone-overlay" aria-label="Platform Safe Zone Guide">
                <div className="sz-top">Top UI Margin</div>
                <div className="sz-right">IG / YT Icons</div>
                <div className="sz-bottom">Caption &amp; Audio Bar Exclusion</div>
              </div>
            )}
          </div>
          {(selectedSnap?.storyboard_path || activeArt?.storyboard_path) && (
            <div className="storyboard-box">
              <span className="stat-label">Storyboard Strip (rev {displayRev})</span>
              <img
                className="storyboard-img"
                src={`/api/projects/${projectId}/media/${activePlan.reel_id}/storyboard?${revQuery}`}
                alt={`Storyboard frames for revision ${displayRev}`}
              />
            </div>
          )}
        </div>

        <div className="review-details">
          <h3>{activePlan.title}</h3>
          <p className="muted">
            Genre: <strong>{activePlan.genre}</strong> · Style:{" "}
            <strong>{activePlan.style_preset}</strong> · Grade:{" "}
            <strong>{activePlan.color_grade}</strong> · Duration:{" "}
            <strong>{activePlan.target_duration_sec.toFixed(1)}s</strong> · Platforms:{" "}
            <strong>{activePlan.platform_targets.join(" + ")}</strong>
          </p>
          <p className="hook-box">
            <strong>Opening Hook:</strong> {activePlan.hook_text} —{" "}
            <span className="muted">{activePlan.hook_rationale}</span>
          </p>

          <div className="qc-split">
            {activeQc && (
              <div className="qc-box">
                <h4>
                  Technical QC (10 Checks):{" "}
                  <span className={activeQc.passed ? "pass-text" : "fail-text"}>
                    {activeQc.passed ? "PASSED" : "DEFECTS DETECTED"}
                  </span>
                </h4>
                <ul className="qc-list">
                  {activeQc.checks.map((chk) => (
                    <li key={chk.name} className={chk.passed ? "qc-pass" : "qc-fail"}>
                      <span>
                        {chk.passed ? "[PASS]" : "[FAIL]"} {chk.name}
                      </span>
                      <small>{chk.detail}</small>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {activeCreativeQc && (
              <div className="qc-box">
                <h4>
                  Creative QC (12 Checks):{" "}
                  <span className={activeCreativeQc.creative_passed ? "pass-text" : "fail-text"}>
                    {activeCreativeQc.creative_passed ? "PASSED" : "NEEDS REVISION"} (
                    {Math.round(activeCreativeQc.overall_score * 100)}%)
                  </span>
                </h4>
                {activeCreativeQc.weaknesses.length > 0 && (
                  <ul className="weakness-list">
                    {activeCreativeQc.weaknesses.map((w, idx) => (
                      <li key={idx}>Weakness: {w}</li>
                    ))}
                  </ul>
                )}
                <ul className="qc-list">
                  {activeCreativeQc.checks.map((chk) => (
                    <li key={chk.name} className={chk.passed ? "qc-pass" : "qc-fail"}>
                      <span>
                        {chk.passed ? "[PASS]" : "[WARN/FIX]"} {chk.name} (
                        {Math.round(chk.score * 100)}%)
                      </span>
                      <small>{chk.detail}</small>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div className="decision-controls">
            <button
              type="button"
              className="btn-approve"
              disabled={busy}
              onClick={() => onReview(activePlan.reel_id, "approved", "Approved in studio UI")}
            >
              Approve Reel ({activeArt?.approval_status ?? "pending"})
            </button>
            <button
              type="button"
              className="btn-reject"
              disabled={busy}
              onClick={() =>
                onReview(activePlan.reel_id, "rejected", feedbackText || "Rejected in studio UI")
              }
            >
              Reject Reel
            </button>
          </div>

          <div className="revision-box">
            <h4>Request Targeted Revision &amp; Re-Render</h4>
            <div className="form-grid-compact">
              <select value={pacingDelta} onChange={(e) => setPacingDelta(e.target.value)}>
                <option value="keep">Pacing: Keep</option>
                <option value="slower">Pacing: Slower</option>
                <option value="faster">Pacing: Faster</option>
              </select>
              <select
                value={graphicsIntensity}
                onChange={(e) => setGraphicsIntensity(e.target.value)}
              >
                <option value="">Graphics: Keep</option>
                <option value="minimal">Graphics: Minimal</option>
                <option value="balanced">Graphics: Balanced</option>
                <option value="dynamic">Graphics: Dynamic</option>
              </select>
              <select
                value={colorGradeOverride}
                onChange={(e) => setColorGradeOverride(e.target.value)}
              >
                <option value="">Color Grade: Keep</option>
                <option value="cinematic_contrast">Cinematic Contrast</option>
                <option value="warm_travel">Warm Travel</option>
                <option value="clean_natural">Clean Natural</option>
                <option value="crisp_high_contrast">Crisp High Contrast</option>
              </select>
            </div>
            <input
              type="text"
              placeholder="Optional updated Opening Hook text (leave blank to keep)"
              value={hookTextOverride}
              onChange={(e) => setHookTextOverride(e.target.value)}
            />
            <div className="actions-row">
              <label className="checkbox-inline">
                <input
                  type="checkbox"
                  checked={preserveTimeline}
                  onChange={(e) => setPreserveTimeline(e.target.checked)}
                />
                <span>Preserve timeline cuts</span>
              </label>
              <label className="checkbox-inline">
                <input
                  type="checkbox"
                  checked={musicOnly}
                  onChange={(e) => setMusicOnly(e.target.checked)}
                />
                <span>Audio/music focus only</span>
              </label>
            </div>
            <textarea
              rows={2}
              placeholder="Describe targeted improvements (hook, caption placement, grade, or audio)..."
              value={feedbackText}
              onChange={(e) => setFeedbackText(e.target.value)}
            />
            <button
              type="button"
              className="btn-secondary"
              disabled={busy || feedbackText.trim().length < 3}
              onClick={() =>
                onRevise(activePlan.reel_id, {
                  feedback_text: feedbackText.trim(),
                  pacing_delta: pacingDelta === "keep" ? undefined : pacingDelta,
                  graphics_intensity: graphicsIntensity || undefined,
                  color_grade_override: colorGradeOverride || undefined,
                  hook_text_override: hookTextOverride.trim() || undefined,
                  preserve_timeline: preserveTimeline,
                  music_only: musicOnly,
                })
              }
            >
              Apply Targeted Revision &amp; Re-Render
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
