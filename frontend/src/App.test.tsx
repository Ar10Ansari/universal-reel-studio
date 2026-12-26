import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { AnalysisSummaryPanel } from "@/modules/analysis";
import { CreativeIntelligencePanel } from "@/modules/creative";
import { ReelReviewPanel } from "@/modules/review";
import { ProjectSetupForm } from "@/modules/projects";
import type {
  CreativeQCReport,
  EditDecisionPlan,
  MusicCandidate,
  ProjectAnalysisSummary,
  ProjectReferenceProfile,
  QCReport,
  RevisionSnapshot,
  TrendMatch,
} from "@/shared/types/studio";

describe("Universal AI Reel Studio Dashboard", () => {
  it("validates and submits project setup form", () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<ProjectSetupForm busy={false} onSubmit={onSubmit} />);

    const folderInput = screen.getByPlaceholderText(/MountainRide/i);
    fireEvent.change(folderInput, { target: { value: "D:\\Clips\\Demo" } });
    fireEvent.click(screen.getByRole("button", { name: /Create & Analyze Folder/i }));

    expect(onSubmit).toHaveBeenCalledTimes(1);
    expect(onSubmit.mock.calls[0][0].requested_reels).toBe(1);
    expect(onSubmit.mock.calls[0][0].platforms).toEqual([
      "instagram_reels",
      "youtube_shorts",
    ]);
    expect(onSubmit.mock.calls[0][0].allow_external_ai).toBe(false);
  });

  it("displays realistic feasibility recommendation vs requested reels", () => {
    const summary: ProjectAnalysisSummary = {
      project_id: "p1",
      asset_count: 3,
      video_count: 3,
      audio_count: 0,
      total_duration_sec: 42,
      scene_count: 6,
      transcript_word_count: 85,
      genre_prediction: {
        scores: { motovlogging: 0.84, travel: 0.45 },
        primary_genre: "motovlogging",
        secondary_genres: ["travel"],
        manual_override: null,
        evidence: ["engine_sound detected"],
      },
      feasibility: {
        requested_reels: 5,
        recommended_reels: 3,
        feasibility_status: "reduced",
        total_source_duration_sec: 42,
        usable_duration_sec: 34,
        distinct_story_count: 3,
        duplicate_clusters_merged: 1,
        reasons: ["Requested 5 Reels, but 3 distinct moments support 3 Reels cleanly."],
      },
    };
    const onGen = vi.fn().mockResolvedValue(undefined);
    render(<AnalysisSummaryPanel summary={summary} busy={false} onGenerateReels={onGen} />);

    expect(screen.getByText(/Recommended: 3 \/ 5 Reels/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Generate 3 Reel/i }));
    expect(onGen).toHaveBeenCalledWith(3);
  });

  it("renders manual review controls and toggles 9:16 safe-zone guide", () => {
    const plan: EditDecisionPlan = {
      reel_id: "reel_01",
      project_id: "p1",
      revision: 1,
      title: "Apex Run",
      platform_targets: ["instagram_reels"],
      target_duration_sec: 22.0,
      genre: "motovlogging",
      style_preset: "kinetic_adrenaline",
      color_grade: "vibrant_clean",
      hook_text: "Watch this corner",
      hook_rationale: "Peak motion opening",
      trend_references: [],
    };
    const qc: Record<string, QCReport> = {
      reel_01: {
        reel_id: "reel_01",
        passed: true,
        checks: [{ name: "resolution_and_aspect", passed: true, severity: "error", detail: "1080x1920", measured_value: "1080x1920" }],
      },
    };
    const onReview = vi.fn().mockResolvedValue(undefined);
    const onRevise = vi.fn().mockResolvedValue(undefined);

    render(
      <ReelReviewPanel
        projectId="p1"
        plans={[plan]}
        artifacts={[
          {
            reel_id: "reel_01",
            project_id: "p1",
            revision: 1,
            platform_target: "instagram_reels",
            video_path: "output/reels/p1/reel_01_rev1.mp4",
            thumbnail_path: "output/thumbnails/p1/reel_01_rev1.jpg",
            duration_sec: 22,
            encoder_used: "h264_nvenc",
            qc_passed: true,
            approval_status: "pending_review",
          },
        ]}
        qcReports={qc}
        busy={false}
        onReview={onReview}
        onRevise={onRevise}
      />,
    );

    expect(screen.getByLabelText("Platform Safe Zone Guide")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Approve Reel/i }));
    expect(onReview).toHaveBeenCalledWith("reel_01", "approved", "Approved in studio UI");
  });

  it("renders Creative Intelligence V2 panel and dispatches music/creative actions", () => {
    const plan: EditDecisionPlan = {
      reel_id: "reel_v2_ui",
      project_id: "p1",
      revision: 1,
      title: "Mountain Descent",
      platform_targets: ["instagram_reels"],
      target_duration_sec: 18.0,
      genre: "motovlogging",
      style_preset: "kinetic_adrenaline",
      color_grade: "vibrant_clean",
      hook_text: "Canyon downshift",
      hook_rationale: "Peak exhaust opening",
      trend_references: ["audio_dir_moto_exhaust_hybrid (fresh)"],
      sound_design: {
        normalize_lufs: -14.0,
        duck_ambient_during_speech: true,
        sfx_cues: [{ cue: "whoosh", time_sec: 2.1 }],
        music_recommendation: {
          mood: "aggressive",
          bpm_range: [126, 160],
          reference_style: "Industrial Sub Hit & Distortion Drive",
          embed_unlicensed_audio: false,
          note: "Direction only",
          candidate_id: "dir_aggressive_rev",
        },
        music_output_mode: "clean_export",
        music_track_path: null,
        music_intensity: 0.55,
        preserve_original_audio: true,
        music_license_verified: false,
        music_license_terms: "",
        sound_design_profile: "motovlogging_v2",
        sound_design_notes: "Preserves engine sound",
      },
      creative_direction: {
        detected_mood: "aggressive",
        secondary_mood: "energetic",
        emotional_arc_summary: "Enter energetic -> climax aggressive",
        story_format: "hook_payoff",
        story_structure: "Hook -> Canyon apex -> Payoff",
        hook_strategy: "engine_rev_or_pov_action",
        editing_style: "kinetic_adrenaline",
        caption_strategy: "bold_highlight",
        transition_plan: "whip_pan synced to beat",
        graphics_plan: "kinetic title",
        suggested_title: "Canyon Apex Run",
        cover_thumbnail_concept: "Sharp apex frame",
        music_candidate_id: "dir_aggressive_rev",
        music_direction_title: "Industrial Sub Hit & Distortion Drive",
        music_compatibility_score: 0.89,
        music_energy: 0.9,
        music_bpm: 138,
        music_selection_reasoning: "High energy matches motion",
        beat_sync_decisions: [
          {
            timestamp_sec: 2.0,
            decision_type: "drop_transition",
            beat_snapped_from_sec: null,
            dialogue_guarded: false,
            rationale: "Synced transition to beat drop",
          },
        ],
        creative_reasoning: "Preserves engine tone with 138 BPM structure.",
      },
    };
    const catalog: MusicCandidate[] = [
      {
        candidate_id: "dir_aggressive_rev",
        title: "Industrial Sub Hit & Distortion Drive",
        artist: "AI Catalog",
        source_type: "catalog_direction",
        genre_tags: ["motovlogging"],
        target_mood: "aggressive",
        secondary_mood: "energetic",
        bpm: 138,
        bpm_range: [126, 160],
        energy_level: 0.9,
        speech_friendliness: 0.35,
        license_status: "clean_recommendation",
        license_verified: false,
        licensing_notes: "Direction recommendation only",
        embed_allowed: false,
      },
    ];
    const trends: TrendMatch[] = [
      {
        age_days: 5,
        freshness_status: "fresh",
        entry: {
          trend_id: "audio_dir_moto_exhaust_hybrid",
          category: "audio_trend",
          title: "Engine Exhaust Highlight",
          description: "Preserve exhaust audio",
          genres: ["motovlogging"],
          source_url: "https://www.youtube.com/creators/shorts/",
          observed_at: "2026-12-01",
          is_recommendation_only: true,
        },
      },
    ];
    const onApply = vi.fn().mockResolvedValue(undefined);
    const onUpload = vi.fn().mockResolvedValue(undefined);
    const onRefresh = vi.fn().mockResolvedValue(undefined);

    render(
      <CreativeIntelligencePanel
        projectId="p1"
        plans={[plan]}
        musicCatalog={catalog}
        trends={trends}
        busy={false}
        onApplyCreative={onApply}
        onUploadMusic={onUpload}
        onRefreshTrends={onRefresh}
      />,
    );

    expect(screen.getByText(/Compatibility 89%/i)).toBeInTheDocument();
    expect(screen.getByText(/Engine Exhaust Highlight/i)).toBeInTheDocument();
    expect(screen.getByText(/drop_transition/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Disable Music/i }));
    expect(onApply).toHaveBeenCalledWith(
      "reel_v2_ui",
      expect.objectContaining({ music_output_mode: "disabled", music_intensity: 0 }),
    );

    fireEvent.click(screen.getByRole("button", { name: /Refresh Trends/i }));
    expect(onRefresh).toHaveBeenCalledTimes(1);
  });

  it("supports reference folder defaults in ProjectSetupForm and renders Reference Style + Three.js preview", () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(
      <ProjectSetupForm
        busy={false}
        defaultRawFolder={"D:\\Workspace\\raw footage"}
        defaultReferencesFolder={"D:\\Workspace\\references"}
        onSubmit={onSubmit}
      />,
    );

    fireEvent.change(screen.getByPlaceholderText(/fast_moto/i), {
      target: { value: "cinematic" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Create & Analyze Folder/i }));
    expect(onSubmit).toHaveBeenCalledWith(
      expect.objectContaining({
        source_folder: "D:\\Workspace\\raw footage",
        references_folder: "D:\\Workspace\\references",
        reference_subfolder: "cinematic",
      }),
    );

    const refProfile: ProjectReferenceProfile = {
      references_dir: "D:\\Workspace\\references",
      subfolder_filter: "cinematic",
      item_count: 2,
      video_count: 1,
      image_count: 1,
      subfolders: ["cinematic"],
      items: [],
      pace_category: "fast_kinetic",
      recommended_avg_cut_sec: 1.4,
      cuts_per_minute: 42.5,
      preferred_transitions: ["whip_cut", "flash_cut"],
      recommended_color_grade: "cinematic_warm",
      palette_hex: ["#D97706", "#0F172A"],
      recommended_caption_style: "bold_keyword_pop",
      recommended_caption_zone: "lower_safe",
      recommended_graphics_intensity: "dynamic",
      camera_motion_style: "kinetic_pan",
      reference_bpm: 126,
      sound_design_hint: "Accent drop cuts cleanly while preserving speech clarity.",
      copyright_policy: "non_copying_inspiration_only",
      inspiration_summary: "Inspired by 2 references: fast_kinetic pace with cinematic_warm grading.",
    };
    const onScanRefs = vi.fn().mockResolvedValue(undefined);

    render(
      <CreativeIntelligencePanel
        projectId="p_ref"
        plans={[]}
        musicCatalog={[]}
        trends={[]}
        referenceProfile={refProfile}
        busy={false}
        onApplyCreative={vi.fn().mockResolvedValue(undefined)}
        onUploadMusic={vi.fn().mockResolvedValue(undefined)}
        onRefreshTrends={vi.fn().mockResolvedValue(undefined)}
        onScanReferences={onScanRefs}
      />,
    );

    expect(screen.getByText(/Reference Style & Procedural Three.js Backdrop/i)).toBeInTheDocument();
    expect(screen.getAllByText(/fast_kinetic/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/non_copying_inspiration_only/i)).toBeInTheDocument();
    expect(screen.getByTestId("three-backdrop-preview")).toBeInTheDocument();
    expect(screen.getByText("#D97706")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Scan References/i }));
    expect(onScanRefs).toHaveBeenCalledTimes(1);
  });

  it("renders separated Technical + Creative QC, revision history, and targeted revision options", () => {
    const plan: EditDecisionPlan = {
      reel_id: "reel_single_01",
      project_id: "p1",
      revision: 2,
      title: "Golden Hour Highway",
      platform_targets: ["instagram_reels", "youtube_shorts"],
      target_duration_sec: 19.5,
      genre: "motovlogging",
      style_preset: "cinematic_moto",
      color_grade: "cinematic_contrast",
      hook_text: "Sunset Canyon Run",
      hook_rationale: "Fast wide opening",
      trend_references: [],
    };
    const qc: Record<string, QCReport> = {
      reel_single_01: {
        reel_id: "reel_single_01",
        passed: true,
        checks: [
          {
            name: "resolution_and_aspect",
            passed: true,
            severity: "error",
            detail: "1080x1920",
            measured_value: "1080x1920",
          },
        ],
      },
    };
    const creativeQc: Record<string, CreativeQCReport> = {
      reel_single_01: {
        reel_id: "reel_single_01",
        revision: 2,
        output_path: "export/p1/reels/reel_single_01_rev2.mp4",
        checked_at: "2026-12-14T00:00:00Z",
        technical_passed: true,
        creative_passed: false,
        overall_score: 0.78,
        checks: [
          {
            name: "hook_strength",
            passed: true,
            score: 0.9,
            severity: "error",
            detail: "Sharp opening frame",
            weakness: null,
            recommended_fix: null,
            affected_segment_idx: null,
          },
        ],
        weaknesses: ["Opening caption sits near helmet brim"],
        storyboard_path: "export/p1/revisions/rev_2/reel_single_01_rev2_storyboard.jpg",
      },
    };
    const revisions: RevisionSnapshot[] = [
      {
        project_id: "p1",
        reel_id: "reel_single_01",
        revision: 1,
        video_path: "export/p1/revisions/rev_1/reel_single_01_rev1.mp4",
        preview_path: null,
        thumbnail_path: "export/p1/revisions/rev_1/reel_single_01_rev1.jpg",
        storyboard_path: "export/p1/revisions/rev_1/reel_single_01_rev1_storyboard.jpg",
        technical_passed: true,
        creative_passed: false,
        creative_score: 0.7,
        weaknesses_targeted: [],
        summary_note: "Initial draft",
        created_at: "2026-12-14T00:00:00Z",
      },
      {
        project_id: "p1",
        reel_id: "reel_single_01",
        revision: 2,
        video_path: "export/p1/revisions/rev_2/reel_single_01_rev2.mp4",
        preview_path: null,
        thumbnail_path: "export/p1/revisions/rev_2/reel_single_01_rev2.jpg",
        storyboard_path: "export/p1/revisions/rev_2/reel_single_01_rev2_storyboard.jpg",
        technical_passed: true,
        creative_passed: false,
        creative_score: 0.78,
        weaknesses_targeted: ["Blurry segment"],
        summary_note: "Swapped blurry take",
        created_at: "2026-12-14T00:01:00Z",
      },
    ];
    const onRevise = vi.fn().mockResolvedValue(undefined);

    render(
      <ReelReviewPanel
        projectId="p1"
        plans={[plan]}
        artifacts={[
          {
            reel_id: "reel_single_01",
            project_id: "p1",
            revision: 2,
            platform_target: "instagram_reels",
            video_path: "export/p1/reels/reel_single_01_rev2.mp4",
            thumbnail_path: "export/p1/thumbnails/reel_single_01_rev2.jpg",
            storyboard_path: "export/p1/revisions/rev_2/reel_single_01_rev2_storyboard.jpg",
            duration_sec: 19.5,
            encoder_used: "h264_nvenc",
            qc_passed: true,
            creative_qc_passed: false,
            creative_score: 0.78,
            approval_status: "pending_review",
          },
        ]}
        qcReports={qc}
        creativeQcReports={creativeQc}
        revisions={revisions}
        busy={false}
        onReview={vi.fn().mockResolvedValue(undefined)}
        onRevise={onRevise}
      />,
    );

    expect(screen.getByText(/Technical QC \(10 Checks\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Creative QC \(12 Checks\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Opening caption sits near helmet brim/i)).toBeInTheDocument();
    expect(screen.getByAltText(/Storyboard frames for revision 2/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /rev 1/i }));
    expect(screen.getByAltText(/Storyboard frames for revision 1/i)).toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText(/Describe targeted improvements/i), {
      target: { value: "Move hook lower on frame" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Apply Targeted Revision/i }));
    expect(onRevise).toHaveBeenCalledWith(
      "reel_single_01",
      expect.objectContaining({
        feedback_text: "Move hook lower on frame",
        preserve_timeline: true,
      }),
    );
  });
});
