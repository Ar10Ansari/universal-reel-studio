import type {
  ApprovalStatus,
  CreativeQCReport,
  DefaultWorkspacePaths,
  EditDecisionPlan,
  EditStyleOption,
  GraphicsIntensity,
  HardwareInfo,
  MusicCandidate,
  MusicOutputMode,
  PlatformTarget,
  Project,
  ProjectAnalysisSummary,
  ProjectReferenceProfile,
  QCReport,
  RenderArtifact,
  RevisionSnapshot,
  TrendMatch,
} from "@/shared/types/studio";

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep fallback HTTP error
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export interface CreateProjectInput {
  name: string;
  source_folder: string;
  references_folder?: string | null;
  reference_subfolder?: string | null;
  requested_reels: number;
  max_revision_cycles?: number;
  platforms: PlatformTarget[];
  graphics_intensity: GraphicsIntensity;
  edit_style?: string;
  allow_external_ai: boolean;
  manual_genre_override: string | null;
  verified_location: string | null;
  brand: {
    creator_name: string;
    handle: string;
    accent_color: string;
    cta_text: string;
  };
}

export const studioApi = {
  getHealth: () =>
    requestJson<{
      status: string;
      hardware: HardwareInfo;
      recovered_jobs: string[];
      default_paths?: DefaultWorkspacePaths;
    }>("/api/health"),

  listEditStyles: () => requestJson<{ styles: EditStyleOption[] }>("/api/edit-styles"),

  listProjects: () => requestJson<{ projects: Project[] }>("/api/projects"),

  createProject: (payload: CreateProjectInput) =>
    requestJson<{ project: Project }>("/api/projects", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  analyzeProject: (projectId: string) =>
    requestJson<{
      job_id: string;
      summary: ProjectAnalysisSummary;
      reference_profile?: ProjectReferenceProfile | null;
    }>(`/api/projects/${projectId}/analyze`, { method: "POST" }),

  getReferencesProfile: (projectId?: string, subfolder?: string) => {
    const params = new URLSearchParams();
    if (projectId) params.set("project_id", projectId);
    if (subfolder) params.set("subfolder", subfolder);
    const qs = params.toString();
    return requestJson<{ reference_profile: ProjectReferenceProfile }>(
      qs ? `/api/references?${qs}` : "/api/references",
    );
  },

  analyzeProjectReferences: (
    projectId: string,
    payload: { references_folder?: string | null; subfolder?: string | null },
  ) =>
    requestJson<{ reference_profile: ProjectReferenceProfile }>(
      `/api/projects/${projectId}/references/analyze`,
      { method: "POST", body: JSON.stringify(payload) },
    ),

  ingestPermittedUrl: (payload: {
    url: string;
    permitted: boolean;
    target_kind: "raw_footage" | "references";
    subfolder?: string | null;
  }) =>
    requestJson<{ download: { saved_path: string; title: string } }>("/api/media/ingest-url", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runProject: (projectId: string, targetCount?: number) =>
    requestJson<{
      job_id: string;
      summary: ProjectAnalysisSummary;
      plans: EditDecisionPlan[];
      artifacts: RenderArtifact[];
      qc_reports?: QCReport[];
      creative_qc_reports?: CreativeQCReport[];
      revisions?: RevisionSnapshot[];
    }>(`/api/projects/${projectId}/run`, {
      method: "POST",
      body: JSON.stringify({ target_count: targetCount ?? null, background: false }),
    }),

  getSummary: (projectId: string) =>
    requestJson<{ summary: ProjectAnalysisSummary }>(`/api/projects/${projectId}/summary`),

  getProjectReels: (projectId: string) =>
    requestJson<{
      plans: EditDecisionPlan[];
      artifacts: RenderArtifact[];
      qc_reports: Record<string, QCReport>;
      creative_qc_reports?: Record<string, CreativeQCReport>;
      revisions?: RevisionSnapshot[];
      resolve_status?: { available: boolean; note: string };
    }>(`/api/projects/${projectId}/reels`),

  reviewReel: (projectId: string, reelId: string, status: ApprovalStatus, feedbackText = "") =>
    requestJson<{ reel_id: string; status: string }>(
      `/api/projects/${projectId}/reels/${reelId}/review`,
      {
        method: "POST",
        body: JSON.stringify({ status, feedback_text: feedbackText }),
      },
    ),

  reviseReel: (
    projectId: string,
    reelId: string,
    payload: {
      feedback_text: string;
      pacing_delta?: string;
      graphics_intensity?: string;
      color_grade_override?: string | null;
      hook_text_override?: string | null;
      preserve_timeline?: boolean;
      music_only?: boolean;
    },
  ) =>
    requestJson<{
      plan: EditDecisionPlan;
      artifact: RenderArtifact;
      qc: QCReport;
      creative_qc?: CreativeQCReport | null;
      revisions?: RevisionSnapshot[];
    }>(
      `/api/projects/${projectId}/reels/${reelId}/revise`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
    ),

  listTrends: (genre?: string) =>
    requestJson<{ trends: TrendMatch[] }>(
      genre ? `/api/trends?genre=${encodeURIComponent(genre)}` : "/api/trends",
    ),

  refreshTrends: (genre?: string, platform?: string) =>
    requestJson<{ summary: { total_entries: number; live_providers_verified: number } }>(
      "/api/trends/refresh",
      {
        method: "POST",
        body: JSON.stringify({ genre: genre ?? null, platform: platform ?? null }),
      },
    ),

  getMusicCatalog: (projectId?: string) =>
    requestJson<{ candidates: MusicCandidate[] }>(
      projectId
        ? `/api/music/catalog?project_id=${encodeURIComponent(projectId)}`
        : "/api/music/catalog",
    ),

  uploadProjectMusic: (
    projectId: string,
    payload: {
      filename: string;
      content_base64: string;
      license_verified: boolean;
      license_terms: string;
      title?: string;
      artist?: string;
    },
  ) =>
    requestJson<{ candidate: MusicCandidate }>(`/api/projects/${projectId}/music/upload`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updateReelCreative: (
    projectId: string,
    reelId: string,
    payload: {
      selected_music_id?: string | null;
      music_output_mode?: MusicOutputMode | null;
      music_intensity: number;
      preserve_original_audio: boolean;
      regenerate: boolean;
      rerender: boolean;
    },
  ) =>
    requestJson<{
      plan: EditDecisionPlan;
      artifact: RenderArtifact | null;
      qc: QCReport | null;
      creative_qc?: CreativeQCReport | null;
      revisions?: RevisionSnapshot[];
    }>(`/api/projects/${projectId}/reels/${reelId}/creative`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getPreferences: () =>
    requestJson<{ preferences: Record<string, unknown>; weights: Record<string, number> }>(
      "/api/preferences",
    ),
};
