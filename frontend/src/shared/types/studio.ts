export type PlatformTarget = "instagram_reels" | "youtube_shorts";
export type GraphicsIntensity = "minimal" | "balanced" | "dynamic";
export type ApprovalStatus = "pending_review" | "approved" | "revision_requested" | "rejected";

export interface HardwareInfo {
  cpu_cores_physical: number;
  cpu_cores_logical: number;
  ram_total_mb: number;
  ram_available_mb: number;
  workspace_free_gb: number;
  gpu_name: string | null;
  nvenc_available: boolean;
  selected_video_encoder: string;
  whisper_device: string;
  whisper_compute_type: string;
}

export interface DefaultWorkspacePaths {
  raw_footage_dir: string;
  references_dir: string;
  export_dir: string;
}

export interface ReferenceItemAnalysis {
  reference_id: string;
  source_path: string;
  filename: string;
  subfolder: string;
  media_kind: "video" | "image";
  duration_sec: number;
  width: number;
  height: number;
  shot_count: number;
  avg_shot_duration_sec: number | null;
  cuts_per_minute: number | null;
  dominant_transitions: string[];
  color_grade_preset: string;
  dominant_palette_hex: string[];
  caption_zone: "upper" | "middle" | "lower_safe";
  typography_style: string;
  camera_motion_style: string;
  reference_bpm: number | null;
  summary_notes: string;
}

export interface ProjectReferenceProfile {
  references_dir: string;
  subfolder_filter: string | null;
  item_count: number;
  video_count: number;
  image_count: number;
  subfolders: string[];
  items: ReferenceItemAnalysis[];
  pace_category: "fast_kinetic" | "dynamic" | "measured" | "cinematic_slow";
  recommended_avg_cut_sec: number;
  cuts_per_minute: number;
  preferred_transitions: string[];
  recommended_color_grade: string;
  palette_hex: string[];
  recommended_caption_style: string;
  recommended_caption_zone: string;
  recommended_graphics_intensity: GraphicsIntensity;
  camera_motion_style: string;
  reference_bpm: number | null;
  sound_design_hint: string;
  copyright_policy: string;
  inspiration_summary: string;
}

export interface BrandConfig {
  creator_name: string;
  handle: string;
  primary_color: string;
  accent_color: string;
  cta_text: string;
}

export interface Project {
  project_id: string;
  name: string;
  source_folder: string;
  references_folder?: string | null;
  reference_subfolder?: string | null;
  requested_reels: number;
  editing_approach?: string;
  reference_mode?: string;
  edit_style?: string;
  max_revision_cycles?: number;
  music_selection_mode?: string;
  platforms: PlatformTarget[];
  graphics_intensity: GraphicsIntensity;
  manual_approval_required: boolean;
  allow_external_ai: boolean;
  manual_genre_override: string | null;
  latest_job_id: string | null;
  latest_job_status: string | null;
  brand: BrandConfig;
}

export interface EditStyleOption {
  name: string;
  label: string;
  genres: string[];
}

export interface FeasibilityReport {
  requested_reels: number;
  recommended_reels: number;
  feasibility_status: "full" | "reduced" | "insufficient";
  total_source_duration_sec: number;
  usable_duration_sec: number;
  distinct_story_count: number;
  duplicate_clusters_merged: number;
  reasons: string[];
}

export interface GenrePrediction {
  scores: Record<string, number>;
  primary_genre: string;
  secondary_genres: string[];
  manual_override: string | null;
  evidence: string[];
}

export interface ProjectAnalysisSummary {
  project_id: string;
  asset_count: number;
  video_count: number;
  audio_count: number;
  total_duration_sec: number;
  scene_count: number;
  transcript_word_count: number;
  genre_prediction: GenrePrediction;
  feasibility: FeasibilityReport;
}

export type MusicOutputMode = "clean_export" | "licensed_music_mix" | "disabled";

export interface BeatSyncDecision {
  timestamp_sec: number;
  decision_type: string;
  beat_snapped_from_sec: number | null;
  dialogue_guarded: boolean;
  rationale: string;
}

export interface CreativeDirectionSummary {
  detected_mood: string;
  secondary_mood: string | null;
  emotional_arc_summary: string;
  story_format: string;
  story_structure: string;
  hook_strategy: string;
  editing_style: string;
  caption_strategy: string;
  transition_plan: string;
  graphics_plan: string;
  suggested_title: string;
  cover_thumbnail_concept: string;
  music_candidate_id: string | null;
  music_direction_title: string;
  music_compatibility_score: number;
  music_energy: number;
  music_bpm: number | null;
  music_selection_reasoning: string;
  beat_sync_decisions: BeatSyncDecision[];
  reference_inspiration_summary?: string;
  reference_palette_hex?: string[];
  reference_caption_zone?: string;
  creative_reasoning: string;
}

export interface MusicRecommendation {
  mood: string;
  bpm_range: [number, number];
  reference_style: string;
  embed_unlicensed_audio: boolean;
  note: string;
  candidate_id?: string | null;
  compatibility_score?: number | null;
  energy_level?: number | null;
  license_status?: string;
}

export interface SoundDesignSpec {
  normalize_lufs: number;
  duck_ambient_during_speech: boolean;
  sfx_cues: Array<Record<string, string | number>>;
  music_recommendation: MusicRecommendation | null;
  music_output_mode: MusicOutputMode;
  music_track_path: string | null;
  music_intensity: number;
  preserve_original_audio: boolean;
  music_license_verified: boolean;
  music_license_terms: string;
  sound_design_profile: string;
  sound_design_notes: string;
}

export interface MusicCandidate {
  candidate_id: string;
  title: string;
  artist: string | null;
  source_type: string;
  genre_tags: string[];
  target_mood: string;
  secondary_mood: string | null;
  bpm: number | null;
  bpm_range: [number, number];
  energy_level: number;
  speech_friendliness: number;
  license_status: string;
  license_verified: boolean;
  licensing_notes: string;
  embed_allowed: boolean;
}

export interface EditDecisionPlan {
  reel_id: string;
  project_id: string;
  revision: number;
  title: string;
  platform_targets: PlatformTarget[];
  target_duration_sec: number;
  genre: string;
  style_preset: string;
  color_grade: string;
  hook_text: string;
  hook_rationale: string;
  trend_references: string[];
  pacing_bpm_sync?: boolean;
  sound_design?: SoundDesignSpec;
  creative_direction?: CreativeDirectionSummary | null;
}

export interface RenderArtifact {
  reel_id: string;
  project_id: string;
  revision: number;
  platform_target: PlatformTarget;
  video_path: string;
  thumbnail_path: string;
  storyboard_path?: string | null;
  duration_sec: number;
  encoder_used: string;
  qc_passed: boolean;
  creative_qc_passed?: boolean | null;
  creative_score?: number | null;
  approval_status: ApprovalStatus;
}

export interface CreativeCheckResult {
  name: string;
  passed: boolean;
  score: number;
  severity: string;
  detail: string;
  weakness: string | null;
  recommended_fix: string | null;
  affected_segment_idx: number | null;
}

export interface CreativeQCReport {
  reel_id: string;
  revision: number;
  output_path: string;
  checked_at: string;
  technical_passed: boolean;
  creative_passed: boolean;
  overall_score: number;
  checks: CreativeCheckResult[];
  weaknesses: string[];
  storyboard_path: string | null;
}

export interface RevisionSnapshot {
  project_id: string;
  reel_id: string;
  revision: number;
  video_path: string;
  preview_path: string | null;
  thumbnail_path: string;
  storyboard_path: string | null;
  technical_passed: boolean;
  creative_passed: boolean;
  creative_score: number;
  weaknesses_targeted: string[];
  summary_note: string;
  created_at: string;
}

export interface QCCheckResult {
  name: string;
  passed: boolean;
  severity: string;
  detail: string;
  measured_value: string | null;
}

export interface QCReport {
  reel_id: string;
  passed: boolean;
  checks: QCCheckResult[];
}

export interface TrendMatch {
  age_days: number;
  freshness_status: "fresh" | "aging" | "stale";
  effective_classification?: string;
  entry: {
    trend_id: string;
    category: string;
    title: string;
    artist_or_creator?: string | null;
    description: string;
    genres: string[];
    mood?: string | null;
    bpm?: number | null;
    source_url: string;
    observed_at: string;
    last_verified_at?: string | null;
    popularity_evidence?: string;
    trend_classification?: string;
    is_recommendation_only?: boolean;
    licensing_notes?: string;
  };
}
