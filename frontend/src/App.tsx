import { useCallback, useEffect, useState } from "react";
import { AnalysisSummaryPanel } from "@/modules/analysis";
import { CreativeIntelligencePanel, type CreativeUpdateInput } from "@/modules/creative";
import { ProjectSetupForm } from "@/modules/projects";
import { ReelReviewPanel, type TargetedRevisionInput } from "@/modules/review";
import { TrendsAndPrefsPanel } from "@/modules/trends";
import { studioApi, type CreateProjectInput } from "@/shared/api-client/client";
import type {
  ApprovalStatus,
  CreativeQCReport,
  DefaultWorkspacePaths,
  EditDecisionPlan,
  HardwareInfo,
  MusicCandidate,
  Project,
  ProjectAnalysisSummary,
  ProjectReferenceProfile,
  QCReport,
  RenderArtifact,
  RevisionSnapshot,
  TrendMatch,
} from "@/shared/types/studio";

export function App() {
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [defaultPaths, setDefaultPaths] = useState<DefaultWorkspacePaths | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProject, setActiveProject] = useState<Project | null>(null);
  const [summary, setSummary] = useState<ProjectAnalysisSummary | null>(null);
  const [referenceProfile, setReferenceProfile] = useState<ProjectReferenceProfile | null>(null);
  const [plans, setPlans] = useState<EditDecisionPlan[]>([]);
  const [artifacts, setArtifacts] = useState<RenderArtifact[]>([]);
  const [qcReports, setQcReports] = useState<Record<string, QCReport>>({});
  const [creativeQcReports, setCreativeQcReports] = useState<Record<string, CreativeQCReport>>({});
  const [revisions, setRevisions] = useState<RevisionSnapshot[]>([]);
  const [resolveStatus, setResolveStatus] = useState<{ available: boolean; note: string } | null>(
    null,
  );
  const [trends, setTrends] = useState<TrendMatch[]>([]);
  const [musicCatalog, setMusicCatalog] = useState<MusicCandidate[]>([]);
  const [preferences, setPreferences] = useState<Record<string, unknown>>({});
  const [weights, setWeights] = useState<Record<string, number>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadGlobals = useCallback(async () => {
    try {
      const [healthRes, projRes, trendRes, prefRes, musicRes] = await Promise.all([
        studioApi.getHealth(),
        studioApi.listProjects(),
        studioApi.listTrends(),
        studioApi.getPreferences(),
        studioApi.getMusicCatalog().catch(() => ({ candidates: [] })),
      ]);
      setHardware(healthRes.hardware);
      setDefaultPaths(healthRes.default_paths ?? null);
      setProjects(projRes.projects);
      setTrends(trendRes.trends);
      setPreferences(prefRes.preferences);
      setWeights(prefRes.weights);
      setMusicCatalog(musicRes.candidates);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to connect to local studio API");
    }
  }, []);

  useEffect(() => {
    void loadGlobals();
  }, [loadGlobals]);

  const selectProject = async (proj: Project) => {
    setActiveProject(proj);
    setError(null);
    try {
      const [sumRes, reelsRes, musicRes, refRes] = await Promise.all([
        studioApi.getSummary(proj.project_id).catch(() => null),
        studioApi.getProjectReels(proj.project_id).catch(() => null),
        studioApi.getMusicCatalog(proj.project_id).catch(() => ({ candidates: [] })),
        studioApi
          .getReferencesProfile(proj.project_id, proj.reference_subfolder ?? undefined)
          .catch(() => null),
      ]);
      setSummary(sumRes?.summary ?? null);
      setReferenceProfile(refRes?.reference_profile ?? null);
      setPlans(reelsRes?.plans ?? []);
      setArtifacts(reelsRes?.artifacts ?? []);
      setQcReports(reelsRes?.qc_reports ?? {});
      setCreativeQcReports(reelsRes?.creative_qc_reports ?? {});
      setRevisions(reelsRes?.revisions ?? []);
      setResolveStatus(reelsRes?.resolve_status ?? null);
      setMusicCatalog(musicRes.candidates);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed loading project");
    }
  };

  const handleCreateAndAnalyze = async (payload: CreateProjectInput) => {
    setBusy(true);
    setError(null);
    try {
      const created = await studioApi.createProject(payload);
      setActiveProject(created.project);
      setProjects((prev) => [created.project, ...prev]);

      const analyzed = await studioApi.analyzeProject(created.project.project_id);
      setSummary(analyzed.summary);
      setReferenceProfile(analyzed.reference_profile ?? null);
      setPlans([]);
      setArtifacts([]);
      setQcReports({});
      setCreativeQcReports({});
      setRevisions([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Project analysis failed");
    } finally {
      setBusy(false);
    }
  };

  const handleGenerateReels = async (targetCount: number) => {
    if (!activeProject) return;
    setBusy(true);
    setError(null);
    try {
      await studioApi.runProject(activeProject.project_id, targetCount);
      const reelsRes = await studioApi.getProjectReels(activeProject.project_id);
      setPlans(reelsRes.plans);
      setArtifacts(reelsRes.artifacts);
      setQcReports(reelsRes.qc_reports);
      setCreativeQcReports(reelsRes.creative_qc_reports ?? {});
      setRevisions(reelsRes.revisions ?? []);
      setResolveStatus(reelsRes.resolve_status ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reel generation failed");
    } finally {
      setBusy(false);
    }
  };

  const handleReview = async (reelId: string, status: ApprovalStatus, feedback: string) => {
    if (!activeProject) return;
    setBusy(true);
    setError(null);
    try {
      await studioApi.reviewReel(activeProject.project_id, reelId, status, feedback);
      const [reelsRes, prefRes] = await Promise.all([
        studioApi.getProjectReels(activeProject.project_id),
        studioApi.getPreferences(),
      ]);
      setArtifacts(reelsRes.artifacts);
      setPreferences(prefRes.preferences);
      setWeights(prefRes.weights);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed recording review");
    } finally {
      setBusy(false);
    }
  };

  const handleRevise = async (reelId: string, payload: TargetedRevisionInput) => {
    if (!activeProject) return;
    setBusy(true);
    setError(null);
    try {
      await studioApi.reviseReel(activeProject.project_id, reelId, payload);
      const [reelsRes, prefRes] = await Promise.all([
        studioApi.getProjectReels(activeProject.project_id),
        studioApi.getPreferences(),
      ]);
      setPlans(reelsRes.plans);
      setArtifacts(reelsRes.artifacts);
      setQcReports(reelsRes.qc_reports);
      setCreativeQcReports(reelsRes.creative_qc_reports ?? {});
      setRevisions(reelsRes.revisions ?? []);
      setPreferences(prefRes.preferences);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Revision failed");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyCreative = async (reelId: string, payload: CreativeUpdateInput) => {
    if (!activeProject) return;
    setBusy(true);
    setError(null);
    try {
      await studioApi.updateReelCreative(activeProject.project_id, reelId, payload);
      const reelsRes = await studioApi.getProjectReels(activeProject.project_id);
      setPlans(reelsRes.plans);
      setArtifacts(reelsRes.artifacts);
      setQcReports(reelsRes.qc_reports);
      setCreativeQcReports(reelsRes.creative_qc_reports ?? {});
      setRevisions(reelsRes.revisions ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed applying creative update");
    } finally {
      setBusy(false);
    }
  };

  const handleUploadMusic = async (payload: {
    filename: string;
    content_base64: string;
    license_verified: boolean;
    license_terms: string;
  }) => {
    if (!activeProject) return;
    setBusy(true);
    setError(null);
    try {
      await studioApi.uploadProjectMusic(activeProject.project_id, payload);
      const musicRes = await studioApi.getMusicCatalog(activeProject.project_id);
      setMusicCatalog(musicRes.candidates);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Music upload failed");
      throw err;
    } finally {
      setBusy(false);
    }
  };

  const handleRefreshTrends = async () => {
    setBusy(true);
    setError(null);
    try {
      const targetGenre =
        summary?.genre_prediction.manual_override ?? summary?.genre_prediction.primary_genre;
      await studioApi.refreshTrends(targetGenre);
      const trendRes = await studioApi.listTrends();
      setTrends(trendRes.trends);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Trend refresh failed");
    } finally {
      setBusy(false);
    }
  };

  const handleScanReferences = async () => {
    if (!activeProject) return;
    setBusy(true);
    setError(null);
    try {
      const refRes = await studioApi.analyzeProjectReferences(activeProject.project_id, {
        references_folder: activeProject.references_folder ?? null,
        subfolder: activeProject.reference_subfolder ?? null,
      });
      setReferenceProfile(refRes.reference_profile);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Reference analysis failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div>
          <h1>Universal AI Reel Studio</h1>
          <p className="subtitle">Local-First Short-Form Video Engine (1080×1920)</p>
        </div>
        {hardware && (
          <div className="hw-pill">
            <span>Encoder: {hardware.selected_video_encoder}</span>
            <span>RAM Avail: {hardware.ram_available_mb} MB</span>
            <span>Free D: {hardware.workspace_free_gb} GB</span>
          </div>
        )}
      </header>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {projects.length > 0 && (
        <div className="project-bar">
          <span className="stat-label">Recent Projects:</span>
          {projects.slice(0, 6).map((p) => (
            <button
              key={p.project_id}
              type="button"
              className={`chip ${activeProject?.project_id === p.project_id ? "active" : ""}`}
              onClick={() => void selectProject(p)}
            >
              {p.name}
            </button>
          ))}
        </div>
      )}

      <main className="studio-stack">
        <ProjectSetupForm
          busy={busy}
          defaultRawFolder={defaultPaths?.raw_footage_dir}
          defaultReferencesFolder={defaultPaths?.references_dir}
          onSubmit={handleCreateAndAnalyze}
        />
        <AnalysisSummaryPanel
          projectId={activeProject?.project_id ?? null}
          summary={summary}
          referenceProfile={referenceProfile}
          busy={busy}
          onGenerateReels={handleGenerateReels}
        />
        <CreativeIntelligencePanel
          projectId={activeProject?.project_id ?? null}
          plans={plans}
          musicCatalog={musicCatalog}
          trends={trends}
          referenceProfile={referenceProfile}
          busy={busy}
          onApplyCreative={handleApplyCreative}
          onUploadMusic={handleUploadMusic}
          onRefreshTrends={handleRefreshTrends}
          onScanReferences={handleScanReferences}
        />
        <ReelReviewPanel
          projectId={activeProject?.project_id ?? null}
          plans={plans}
          artifacts={artifacts}
          qcReports={qcReports}
          creativeQcReports={creativeQcReports}
          revisions={revisions}
          resolveStatus={resolveStatus}
          busy={busy}
          onReview={handleReview}
          onRevise={handleRevise}
        />
        <TrendsAndPrefsPanel trends={trends} preferences={preferences} weights={weights} />
      </main>
    </div>
  );
}
