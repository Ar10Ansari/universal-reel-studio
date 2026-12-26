import { useEffect, useState, type FormEvent } from "react";
import type { EditStyleOption, GraphicsIntensity, PlatformTarget } from "@/shared/types/studio";
import { studioApi, type CreateProjectInput } from "@/shared/api-client/client";

interface ProjectSetupFormProps {
  busy: boolean;
  defaultRawFolder?: string;
  defaultReferencesFolder?: string;
  onSubmit: (payload: CreateProjectInput) => Promise<void>;
}

export function ProjectSetupForm({
  busy,
  defaultRawFolder = "",
  defaultReferencesFolder = "",
  onSubmit,
}: ProjectSetupFormProps) {
  const [name, setName] = useState("Single Reel Perfection Project");
  const [sourceFolder, setSourceFolder] = useState(defaultRawFolder);
  const [referencesFolder, setReferencesFolder] = useState(defaultReferencesFolder);
  const [referenceSubfolder, setReferenceSubfolder] = useState("");
  const [requestedReels, setRequestedReels] = useState(1);
  const [maxRevisionCycles, setMaxRevisionCycles] = useState(3);
  const [platforms, setPlatforms] = useState<PlatformTarget[]>([
    "instagram_reels",
    "youtube_shorts",
  ]);
  const [intensity, setIntensity] = useState<GraphicsIntensity>("balanced");
  const [editStyle, setEditStyle] = useState("auto");
  const [styles, setStyles] = useState<EditStyleOption[]>([]);
  const [creatorName, setCreatorName] = useState("Reel Studio Creator");
  const [handle, setHandle] = useState("@creator");
  const [verifiedLocation, setVerifiedLocation] = useState("");
  const [allowExternalAi, setAllowExternalAi] = useState(false);

  useEffect(() => {
    if (defaultRawFolder && !sourceFolder) {
      setSourceFolder(defaultRawFolder);
    }
  }, [defaultRawFolder, sourceFolder]);

  useEffect(() => {
    if (defaultReferencesFolder && !referencesFolder) {
      setReferencesFolder(defaultReferencesFolder);
    }
  }, [defaultReferencesFolder, referencesFolder]);

  useEffect(() => {
    let current = true;
    // Without the list the two built-in choices below still work.
    studioApi
      .listEditStyles()
      .then((res) => {
        if (current) setStyles(res.styles ?? []);
      })
      .catch(() => undefined);
    return () => {
      current = false;
    };
  }, []);

  const togglePlatform = (target: PlatformTarget) => {
    setPlatforms((prev) => {
      if (prev.includes(target)) {
        return prev.length > 1 ? prev.filter((p) => p !== target) : prev;
      }
      return [...prev, target];
    });
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!sourceFolder.trim()) return;
    await onSubmit({
      name: name.trim() || "Reel Project",
      source_folder: sourceFolder.trim(),
      references_folder: referencesFolder.trim() || null,
      reference_subfolder: referenceSubfolder.trim() || null,
      requested_reels: requestedReels,
      max_revision_cycles: maxRevisionCycles,
      platforms,
      graphics_intensity: intensity,
      edit_style: editStyle,
      allow_external_ai: allowExternalAi,
      manual_genre_override: null,
      verified_location: verifiedLocation.trim() || null,
      brand: {
        creator_name: creatorName.trim() || "Reel Studio Creator",
        handle: handle.trim(),
        accent_color: "#F59E0B",
        cta_text: handle.trim() ? `Follow ${handle.trim()}` : "Follow for more",
      },
    });
  };

  return (
    <form className="panel" onSubmit={handleSubmit} aria-label="Create Reel Project">
      <div className="panel-header">
        <h2>1. Footage &amp; Reference Setup</h2>
        <span className="badge">Single-Reel Perfection · Reference-Driven</span>
      </div>

      <div className="form-grid">
        <label className="field">
          <span>Project Name</span>
          <input value={name} onChange={(e) => setName(e.target.value)} required />
        </label>

        <label className="field">
          <span>Local Footage Folder</span>
          <input
            placeholder="D:\Footage\MountainRide"
            value={sourceFolder}
            onChange={(e) => setSourceFolder(e.target.value)}
            required
          />
        </label>

        <label className="field">
          <span>References Folder (Optional)</span>
          <input
            placeholder="D:\Footage\References"
            value={referencesFolder}
            onChange={(e) => setReferencesFolder(e.target.value)}
          />
        </label>

        <label className="field">
          <span>Reference Subfolder Filter (Optional)</span>
          <input
            placeholder="e.g. fast_moto or dark_cinematic"
            value={referenceSubfolder}
            onChange={(e) => setReferenceSubfolder(e.target.value)}
          />
        </label>

        <label className="field">
          <span>Target Reels (Single-Reel Default: 1)</span>
          <input
            type="number"
            min={1}
            max={25}
            value={requestedReels}
            onChange={(e) => setRequestedReels(Number(e.target.value) || 1)}
          />
        </label>

        <label className="field">
          <span>Max Iterative Cycles (1–3)</span>
          <input
            type="number"
            min={1}
            max={3}
            value={maxRevisionCycles}
            onChange={(e) => setMaxRevisionCycles(Math.min(3, Math.max(1, Number(e.target.value) || 3)))}
          />
        </label>

        <label className="field">
          <span>Graphics Intensity</span>
          <select
            value={intensity}
            onChange={(e) => setIntensity(e.target.value as GraphicsIntensity)}
          >
            <option value="minimal">Minimal (Captions + Hook)</option>
            <option value="balanced">Balanced (Recommended)</option>
            <option value="dynamic">Dynamic (Callouts + Motion)</option>
          </select>
        </label>

        <label className="field">
          <span>Edit Style</span>
          <select value={editStyle} onChange={(e) => setEditStyle(e.target.value)}>
            <option value="auto">Auto (fits the genre)</option>
            {styles.map((style) => (
              <option key={style.name} value={style.name}>
                {style.label}
              </option>
            ))}
            <option value="classic">Classic (plain cuts)</option>
          </select>
        </label>

        <label className="field">
          <span>Creator Name</span>
          <input value={creatorName} onChange={(e) => setCreatorName(e.target.value)} />
        </label>

        <label className="field">
          <span>Creator Handle</span>
          <input value={handle} onChange={(e) => setHandle(e.target.value)} />
        </label>

        <label className="field">
          <span>Verified Location (Optional)</span>
          <input
            placeholder="Only shown if verified"
            value={verifiedLocation}
            onChange={(e) => setVerifiedLocation(e.target.value)}
          />
        </label>

        <div className="field">
          <span>Target Platforms</span>
          <div className="chip-row">
            <button
              type="button"
              className={`chip ${platforms.includes("instagram_reels") ? "active" : ""}`}
              onClick={() => togglePlatform("instagram_reels")}
            >
              Instagram Reels
            </button>
            <button
              type="button"
              className={`chip ${platforms.includes("youtube_shorts") ? "active" : ""}`}
              onClick={() => togglePlatform("youtube_shorts")}
            >
              YouTube Shorts
            </button>
          </div>
        </div>
      </div>

      <label className="checkbox-row">
        <input
          type="checkbox"
          checked={allowExternalAi}
          onChange={(e) => setAllowExternalAi(e.target.checked)}
        />
        <span>Allow optional external Gemini API refinement (requires GEMINI_API_KEY)</span>
      </label>

      <div className="actions-row">
        <button className="btn-primary" type="submit" disabled={busy || !sourceFolder.trim()}>
          {busy ? "Processing..." : "Create & Analyze Folder"}
        </button>
        {(defaultRawFolder || defaultReferencesFolder) && (
          <button
            type="button"
            disabled={busy}
            onClick={() => {
              if (defaultRawFolder) setSourceFolder(defaultRawFolder);
              if (defaultReferencesFolder) setReferencesFolder(defaultReferencesFolder);
            }}
          >
            Use Workspace Defaults
          </button>
        )}
      </div>
    </form>
  );
}
