import { useState } from "react";
import type { ProjectAnalysisSummary, ProjectReferenceProfile } from "@/shared/types/studio";

interface AnalysisSummaryPanelProps {
  projectId?: string | null;
  summary: ProjectAnalysisSummary | null;
  referenceProfile?: ProjectReferenceProfile | null;
  busy: boolean;
  onGenerateReels: (targetCount: number) => Promise<void>;
}

export function AnalysisSummaryPanel({
  projectId = null,
  summary,
  referenceProfile = null,
  busy,
  onGenerateReels,
}: AnalysisSummaryPanelProps) {
  const [overrideCount, setOverrideCount] = useState<number | null>(null);

  if (!summary) {
    return (
      <section className="panel empty-state">
        <h2>2. Intelligence &amp; Feasibility Analysis</h2>
        <p className="muted">
          Create and analyze a local footage folder to inspect detected genres, scenes, audio
          transcription, and honest Reel capacity.
        </p>
      </section>
    );
  }

  const effectiveTarget = overrideCount ?? summary.feasibility.recommended_reels;
  const topGenres = Object.entries(summary.genre_prediction.scores)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 5);

  return (
    <section className="panel">
      <div className="panel-header">
        <h2>2. Intelligence, Reference &amp; Footage Analysis</h2>
        <span className={`badge status-${summary.feasibility.feasibility_status}`}>
          {summary.feasibility.recommended_reels === 1
            ? "Single Perfected Reel (Shared IG + YT)"
            : `Recommended: ${summary.feasibility.recommended_reels} / ${summary.feasibility.requested_reels} Reels`}
        </span>
      </div>

      <div className="stats-grid">
        <div className="stat-card">
          <span className="stat-label">Media Assets</span>
          <strong>
            {summary.asset_count} ({summary.video_count} video, {summary.audio_count} audio)
          </strong>
        </div>
        <div className="stat-card">
          <span className="stat-label">Total / Usable Duration</span>
          <strong>
            {summary.total_duration_sec.toFixed(1)}s /{" "}
            {summary.feasibility.usable_duration_sec.toFixed(1)}s
          </strong>
        </div>
        <div className="stat-card">
          <span className="stat-label">Detected Scenes</span>
          <strong>{summary.scene_count}</strong>
        </div>
        <div className="stat-card">
          <span className="stat-label">Transcript Words</span>
          <strong>{summary.transcript_word_count}</strong>
        </div>
      </div>

      <div className="split-columns">
        <div>
          <h3>Genre Classification ({summary.genre_prediction.primary_genre})</h3>
          <ul className="score-list">
            {topGenres.map(([genre, score]) => (
              <li key={genre}>
                <span>{genre}</span>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${Math.round(score * 100)}%` }} />
                </div>
                <span className="mono">{Math.round(score * 100)}%</span>
              </li>
            ))}
          </ul>
        </div>

        <div>
          <h3>Feasibility Explanation</h3>
          <ul className="reason-list">
            {summary.feasibility.reasons.map((reason, i) => (
              <li key={i}>{reason}</li>
            ))}
          </ul>
        </div>
      </div>

      {projectId && referenceProfile && referenceProfile.item_count > 0 && (
        <div className="reference-benchmark-box">
          <h3>Reference Benchmark Preview &amp; Style Extraction</h3>
          <div className="ref-preview-grid">
            {referenceProfile.video_count > 0 && (
              <video
                className="ref-video-player"
                controls
                muted
                src={`/api/projects/${projectId}/reference-video`}
              />
            )}
            <dl className="creative-dl">
              <dt>Reference Pace</dt>
              <dd>
                <span className="badge">{referenceProfile.pace_category}</span> ·{" "}
                {referenceProfile.cuts_per_minute.toFixed(1)} cuts/min (~
                {referenceProfile.recommended_avg_cut_sec.toFixed(1)}s shots)
              </dd>
              <dt>Color &amp; Transitions</dt>
              <dd>
                {referenceProfile.recommended_color_grade} ·{" "}
                {referenceProfile.preferred_transitions.join(", ")}
              </dd>
              <dt>Caption Safe Zone</dt>
              <dd>
                {referenceProfile.recommended_caption_zone} ({referenceProfile.recommended_caption_style})
              </dd>
              <dt>Benchmark Note</dt>
              <dd>{referenceProfile.inspiration_summary}</dd>
            </dl>
          </div>
        </div>
      )}

      <div className="actions-row">
        <label className="inline-field">
          <span>Target Quantity:</span>
          <input
            type="number"
            min={1}
            max={25}
            value={effectiveTarget}
            onChange={(e) => setOverrideCount(Math.max(1, Number(e.target.value) || 1))}
          />
        </label>
        <button
          className="btn-primary"
          disabled={busy || summary.feasibility.distinct_story_count === 0}
          onClick={() => onGenerateReels(effectiveTarget)}
        >
          {busy
            ? "Editing & Running Iterative QC..."
            : effectiveTarget === 1
              ? "Generate Perfected Single Reel"
              : `Generate ${effectiveTarget} Reel(s)`}
        </button>
      </div>
    </section>
  );
}
