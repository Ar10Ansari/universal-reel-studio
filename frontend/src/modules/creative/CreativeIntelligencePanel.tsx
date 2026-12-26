import { useEffect, useState } from "react";
import type {
  EditDecisionPlan,
  MusicCandidate,
  MusicOutputMode,
  ProjectReferenceProfile,
  TrendMatch,
} from "@/shared/types/studio";
import { ThreeBackdropPreview } from "./ThreeBackdropPreview";

export interface CreativeUpdateInput {
  selected_music_id: string | null;
  music_output_mode: MusicOutputMode | null;
  music_intensity: number;
  preserve_original_audio: boolean;
  regenerate: boolean;
  rerender: boolean;
}

interface CreativeIntelligencePanelProps {
  projectId: string | null;
  plans: EditDecisionPlan[];
  musicCatalog: MusicCandidate[];
  trends: TrendMatch[];
  referenceProfile?: ProjectReferenceProfile | null;
  busy: boolean;
  onApplyCreative: (reelId: string, payload: CreativeUpdateInput) => Promise<void>;
  onUploadMusic: (payload: {
    filename: string;
    content_base64: string;
    license_verified: boolean;
    license_terms: string;
  }) => Promise<void>;
  onRefreshTrends: () => Promise<void>;
  onScanReferences?: () => Promise<void>;
}

async function fileToBase64(file: File): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export function CreativeIntelligencePanel({
  projectId,
  plans,
  musicCatalog,
  trends,
  referenceProfile = null,
  busy,
  onApplyCreative,
  onUploadMusic,
  onRefreshTrends,
  onScanReferences,
}: CreativeIntelligencePanelProps) {
  const [selectedReelId, setSelectedReelId] = useState<string>("");
  const activePlan = plans.find((p) => p.reel_id === selectedReelId) ?? plans[0] ?? null;

  const [selectedMusicId, setSelectedMusicId] = useState<string>("");
  const [musicIntensity, setMusicIntensity] = useState<number>(0.45);
  const [preserveOriginalAudio, setPreserveOriginalAudio] = useState<boolean>(true);
  const [licenseConfirmed, setLicenseConfirmed] = useState<boolean>(false);
  const [licenseTerms, setLicenseTerms] = useState<string>("Creator-owned / licensed master");
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);

  useEffect(() => {
    if (activePlan) {
      setSelectedMusicId(
        activePlan.creative_direction?.music_candidate_id ??
          activePlan.sound_design?.music_recommendation?.candidate_id ??
          "",
      );
      setMusicIntensity(activePlan.sound_design?.music_intensity ?? 0.45);
      setPreserveOriginalAudio(activePlan.sound_design?.preserve_original_audio ?? true);
    }
  }, [activePlan]);

  const renderReferenceCard = (mood: string, paletteOverride?: string[]) => {
    const paletteHex =
      (paletteOverride && paletteOverride.length > 0 ? paletteOverride : null) ??
      referenceProfile?.palette_hex ??
      [];
    if (!referenceProfile && paletteHex.length === 0) {
      return null;
    }
    return (
      <div className="reference-banner">
        <div className="panel-head-row">
          <div>
            <h3>Reference Style &amp; Procedural Three.js Backdrop</h3>
            <p className="subtitle-sm">
              {referenceProfile?.inspiration_summary ||
                "Copyright-safe palette and pacing inspiration synthesized from workspace references."}
            </p>
          </div>
          {onScanReferences && projectId && (
            <button type="button" disabled={busy} onClick={() => void onScanReferences()}>
              Scan References
            </button>
          )}
        </div>
        <div className="creative-subgrid">
          {referenceProfile ? (
            <dl className="creative-dl">
              <dt>Items Analyzed</dt>
              <dd>
                {referenceProfile.item_count} ({referenceProfile.video_count} videos,{" "}
                {referenceProfile.image_count} images)
              </dd>
              <dt>Pacing Profile</dt>
              <dd>
                <span className="badge">{referenceProfile.pace_category}</span> ~
                {referenceProfile.recommended_avg_cut_sec.toFixed(1)}s cuts (
                {referenceProfile.cuts_per_minute.toFixed(1)} cuts/min)
              </dd>
              <dt>Color &amp; Transitions</dt>
              <dd>
                {referenceProfile.recommended_color_grade} ·{" "}
                {referenceProfile.preferred_transitions.join(", ")}
              </dd>
              <dt>Caption Zone</dt>
              <dd>
                {referenceProfile.recommended_caption_zone} ({referenceProfile.recommended_caption_style})
              </dd>
              <dt>Copyright Policy</dt>
              <dd>{referenceProfile.copyright_policy}</dd>
            </dl>
          ) : (
            <p className="subtitle-sm">
              Palette and procedural Three.js ambient motion synced to current Reel mood ({mood}).
            </p>
          )}
          <ThreeBackdropPreview mood={mood} paletteHex={paletteHex} />
        </div>
      </div>
    );
  };

  if (!projectId || !activePlan) {
    return (
      <section className="panel muted-panel">
        <h2>Creative Intelligence V2</h2>
        <p>
          Generate Reels first to inspect detected mood, beat-sync map, music compatibility,
          licensing controls, and trend evidence.
        </p>
        {projectId && renderReferenceCard(referenceProfile?.pace_category ?? "cinematic")}
      </section>
    );
  }

  const cd = activePlan.creative_direction;
  const sd = activePlan.sound_design;
  const genreTrends = trends
    .filter((t) => t.entry.genres.includes(activePlan.genre) || t.entry.genres.includes("mixed"))
    .slice(0, 5);

  const selectedCand = musicCatalog.find((c) => c.candidate_id === selectedMusicId) ?? null;

  const handleFileUpload = async (file: File | undefined) => {
    if (!file) return;
    if (!licenseConfirmed) {
      setUploadStatus("Confirm music usage rights checkbox before uploading a track.");
      return;
    }
    setUploadStatus("Analyzing uploaded audio via local DSP...");
    try {
      const b64 = await fileToBase64(file);
      await onUploadMusic({
        filename: file.name,
        content_base64: b64,
        license_verified: true,
        license_terms: licenseTerms,
      });
      setUploadStatus(`Uploaded & analyzed ${file.name}. Ready to mix.`);
    } catch (err) {
      setUploadStatus(err instanceof Error ? err.message : "Upload failed");
    }
  };

  return (
    <section className="panel">
      <div className="panel-head-row">
        <div>
          <h2>Creative Intelligence V2</h2>
          <p className="subtitle-sm">
            AI decides creative strategy automatically; approve or customize music & pacing below.
          </p>
        </div>
        <button type="button" disabled={busy} onClick={() => void onRefreshTrends()}>
          Refresh Trends
        </button>
      </div>

      <div className="tab-strip">
        {plans.map((p) => (
          <button
            key={p.reel_id}
            type="button"
            className={`chip ${p.reel_id === activePlan.reel_id ? "active" : ""}`}
            onClick={() => setSelectedReelId(p.reel_id)}
          >
            {p.reel_id} ({p.genre})
          </button>
        ))}
      </div>

      <div className="creative-grid">
        <div className="creative-card">
          <h3>Direction, Mood & Energy</h3>
          <dl className="creative-dl">
            <dt>Genre & Mood</dt>
            <dd>
              <strong>{activePlan.genre}</strong> ·{" "}
              <span className="badge">{cd?.detected_mood ?? sd?.music_recommendation?.mood ?? "versatile"}</span>
              {cd?.secondary_mood ? ` / ${cd.secondary_mood}` : ""}
            </dd>

            <dt>Suggested Editing Style</dt>
            <dd>
              {cd?.editing_style ?? activePlan.style_preset} ({cd?.story_format ?? "story_progression"})
            </dd>

            <dt>Recommended Music</dt>
            <dd>
              {cd?.music_direction_title || sd?.music_recommendation?.reference_style || "Platform Cue"}
              {cd ? ` · Compatibility ${(cd.music_compatibility_score * 100).toFixed(0)}%` : ""}
            </dd>

            <dt>BPM & Energy</dt>
            <dd>
              {cd?.music_bpm ? `${cd.music_bpm} BPM` : "Range guided"} · Energy{" "}
              {cd ? `${Math.round(cd.music_energy * 100)}%` : "Balanced"}
            </dd>

            <dt>Music Licensing Status</dt>
            <dd>
              <span className="badge">
                {sd?.music_output_mode ?? "clean_export"}
              </span>{" "}
              {sd?.music_license_verified
                ? `(Verified: ${sd.music_license_terms})`
                : "(No copyrighted music embedded — safe clean stem)"}
            </dd>
          </dl>

          <p className="creative-reason">
            <strong>Creative Reasoning:</strong>{" "}
            {cd?.creative_reasoning || activePlan.hook_rationale}
          </p>
          {cd?.reference_inspiration_summary && (
            <p className="creative-reason">
              <strong>Reference Inspiration:</strong> {cd.reference_inspiration_summary}
            </p>
          )}
        </div>

        <div className="creative-card">
          <h3>Music & Creative Controls</h3>
          <label>
            Music Direction / Verified Upload
            <select
              aria-label="Music Option Select"
              value={selectedMusicId}
              onChange={(e) => setSelectedMusicId(e.target.value)}
            >
              <option value="">AI Recommended Default</option>
              {musicCatalog.map((c) => (
                <option key={c.candidate_id} value={c.candidate_id}>
                  {c.title} [{c.target_mood}
                  {c.bpm ? `, ${Math.round(c.bpm)} BPM` : ""}]{" "}
                  {c.license_verified ? "(Verified Audio)" : "(Clean Cue)"}
                </option>
              ))}
            </select>
          </label>

          <label>
            Music Intensity ({Math.round(musicIntensity * 100)}%)
            <input
              type="range"
              aria-label="Music Intensity Slider"
              min={0}
              max={1}
              step={0.05}
              value={musicIntensity}
              onChange={(e) => setMusicIntensity(Number(e.target.value))}
            />
          </label>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={preserveOriginalAudio}
              onChange={(e) => setPreserveOriginalAudio(e.target.checked)}
            />
            Preserve Original Footage Audio (Engine / Ambience / Speech)
          </label>

          <div className="creative-actions">
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void onApplyCreative(activePlan.reel_id, {
                  selected_music_id: null,
                  music_output_mode: null,
                  music_intensity: musicIntensity,
                  preserve_original_audio: preserveOriginalAudio,
                  regenerate: true,
                  rerender: true,
                })
              }
            >
              Accept AI Recommendation
            </button>

            <button
              type="button"
              className="primary-btn"
              disabled={busy}
              onClick={() =>
                void onApplyCreative(activePlan.reel_id, {
                  selected_music_id: selectedMusicId || null,
                  music_output_mode:
                    selectedCand?.license_verified && selectedCand.embed_allowed
                      ? "licensed_music_mix"
                      : "clean_export",
                  music_intensity: musicIntensity,
                  preserve_original_audio: preserveOriginalAudio,
                  regenerate: true,
                  rerender: true,
                })
              }
            >
              Regenerate Creative Plan
            </button>

            <button
              type="button"
              className="danger-btn"
              disabled={busy}
              onClick={() =>
                void onApplyCreative(activePlan.reel_id, {
                  selected_music_id: null,
                  music_output_mode: "disabled",
                  music_intensity: 0.0,
                  preserve_original_audio: true,
                  regenerate: false,
                  rerender: true,
                })
              }
            >
              Disable Music
            </button>
          </div>

          <div className="upload-box">
            <strong>Upload Own Licensed Music Track</strong>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={licenseConfirmed}
                onChange={(e) => setLicenseConfirmed(e.target.checked)}
              />
              I confirm I own or hold usage rights for this audio file
            </label>
            <input
              type="text"
              value={licenseTerms}
              onChange={(e) => setLicenseTerms(e.target.value)}
              placeholder="License source / rights note"
            />
            <input
              type="file"
              aria-label="Upload Music File"
              accept=".wav,.mp3,.m4a,.aac,.flac"
              disabled={busy}
              onChange={(e) => void handleFileUpload(e.target.files?.[0])}
            />
            {uploadStatus && <p className="subtitle-sm">{uploadStatus}</p>}
          </div>
        </div>
      </div>

      <div className="creative-subgrid">
        <div>
          <h3>Beat-Sync Preview</h3>
          {cd && cd.beat_sync_decisions.length > 0 ? (
            <ul className="beat-list">
              {cd.beat_sync_decisions.slice(0, 8).map((b, i) => (
                <li key={`${b.timestamp_sec}_${i}`}>
                  <code>{b.timestamp_sec.toFixed(2)}s</code>{" "}
                  <strong>{b.decision_type}</strong>
                  {b.dialogue_guarded ? " [Dialogue Guarded]" : ""} — {b.rationale}
                </li>
              ))}
            </ul>
          ) : (
            <p className="subtitle-sm">Continuous dialogue-safe story cuts.</p>
          )}
        </div>

        <div>
          <h3>Available Trend Suggestions</h3>
          <ul className="beat-list">
            {genreTrends.map((t) => (
              <li key={t.entry.trend_id}>
                <strong>{t.entry.title}</strong>{" "}
                <span className="badge">
                  {t.entry.is_recommendation_only
                    ? "Recommendation"
                    : (t.effective_classification ?? t.entry.trend_classification ?? t.freshness_status)}
                </span>{" "}
                ({t.freshness_status})
              </li>
            ))}
          </ul>
        </div>
      </div>

      {renderReferenceCard(
        cd?.detected_mood ?? sd?.music_recommendation?.mood ?? "versatile",
        cd?.reference_palette_hex,
      )}
    </section>
  );
}
