"""Application settings with workspace-local D-drive path isolation."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.security.paths import validate_contained_path


def _default_workspace_root() -> Path:
    return Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Runtime configuration for Universal AI Reel Studio."""

    model_config = SettingsConfigDict(
        env_prefix="REEL_STUDIO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    workspace_root: Path = Field(default_factory=_default_workspace_root)
    host: str = Field(default="127.0.0.1", description="Local bind host")
    port: int = Field(default=8742, ge=1024, le=65535)

    whisper_model: str = Field(default="base", description="Faster-Whisper model size")
    whisper_device: str = Field(default="cpu", description="Execution device (cpu or cuda)")
    whisper_compute_type: str = Field(default="int8", description="ctranslate2 quantization")
    prefer_nvenc: bool = Field(default=True, description="Probe and use h264_nvenc if available")
    proxy_height: int = Field(default=540, ge=360, le=1080)
    enforce_workspace_caches: bool = Field(
        default=True,
        description="Redirect HF/Torch/Temp caches into workspace drive",
    )

    gemini_model: str = Field(default="gemini-2.5-flash")
    max_memory_budget_mb: int = Field(default=2560, ge=512)
    raw_footage_path: Path | None = Field(
        default=None,
        description="Optional custom raw footage root directory",
    )
    references_path: Path | None = Field(
        default=None,
        description="Optional custom reference inspiration root directory",
    )
    export_path: Path | None = Field(
        default=None,
        description="Optional custom export root directory",
    )

    @property
    def raw_footage_dir(self) -> Path:
        if self.raw_footage_path is not None:
            return self.raw_footage_path.expanduser().resolve()
        return self.workspace_root / "raw footage"

    @property
    def references_dir(self) -> Path:
        if self.references_path is not None:
            return self.references_path.expanduser().resolve()
        return self.workspace_root / "references"

    @property
    def export_dir(self) -> Path:
        if self.export_path is not None:
            return self.export_path.expanduser().resolve()
        return self.workspace_root / "export"

    @property
    def input_dir(self) -> Path:
        """Backward-compatible alias pointing to raw footage/."""
        return self.raw_footage_dir

    @property
    def processing_dir(self) -> Path:
        return self.workspace_root / "processing"

    @property
    def proxies_dir(self) -> Path:
        return self.processing_dir / "proxies"

    @property
    def tmp_dir(self) -> Path:
        return self.processing_dir / "tmp"

    @property
    def overlays_dir(self) -> Path:
        return self.processing_dir / "overlays"

    @property
    def output_dir(self) -> Path:
        """Backward-compatible alias pointing to export/."""
        return self.export_dir

    @property
    def reels_output_dir(self) -> Path:
        return self.export_dir / "reels"

    @property
    def shorts_output_dir(self) -> Path:
        return self.export_dir / "shorts"

    @property
    def previews_dir(self) -> Path:
        return self.export_dir / "previews"

    @property
    def thumbnails_dir(self) -> Path:
        return self.export_dir / "thumbnails"

    @property
    def reports_dir(self) -> Path:
        return self.export_dir / "reports"

    @property
    def creative_reports_dir(self) -> Path:
        return self.export_dir / "creative_reports"

    def project_export_dir(self, project_id: str) -> Path:
        """Per-project root directory export/<project_id>/."""
        return validate_contained_path(project_id, self.export_dir)

    def project_reels_dir(self, project_id: str) -> Path:
        return self.project_export_dir(project_id) / "reels"

    def project_shorts_dir(self, project_id: str) -> Path:
        return self.project_export_dir(project_id) / "shorts"

    def project_previews_dir(self, project_id: str) -> Path:
        return self.project_export_dir(project_id) / "previews"

    def project_thumbnails_dir(self, project_id: str) -> Path:
        return self.project_export_dir(project_id) / "thumbnails"

    def project_reports_dir(self, project_id: str) -> Path:
        return self.project_export_dir(project_id) / "reports"

    def project_creative_reports_dir(self, project_id: str) -> Path:
        return self.project_export_dir(project_id) / "creative_reports"

    def project_revisions_dir(self, project_id: str) -> Path:
        return self.project_export_dir(project_id) / "revisions"

    def ensure_project_export_dirs(self, project_id: str) -> Path:
        """Create per-project export/<project_id>/ folders."""
        root = self.project_export_dir(project_id)
        for sub in (
            self.project_reels_dir(project_id),
            self.project_shorts_dir(project_id),
            self.project_previews_dir(project_id),
            self.project_thumbnails_dir(project_id),
            self.project_reports_dir(project_id),
            self.project_creative_reports_dir(project_id),
            self.project_revisions_dir(project_id),
        ):
            sub.mkdir(parents=True, exist_ok=True)
        return root

    @property
    def data_dir(self) -> Path:
        return self.workspace_root / "data"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "reel_studio.db"

    @property
    def logs_dir(self) -> Path:
        return self.workspace_root / "logs"

    @property
    def config_dir(self) -> Path:
        return self.workspace_root / "config"

    @property
    def assets_dir(self) -> Path:
        return self.workspace_root / "assets"

    @property
    def user_music_dir(self) -> Path:
        return self.assets_dir / "user_music"

    @property
    def templates_dir(self) -> Path:
        return self.workspace_root / "templates"

    @property
    def cache_dir(self) -> Path:
        return self.workspace_root / ".cache"

    @property
    def hf_cache_dir(self) -> Path:
        return self.cache_dir / "huggingface"

    @property
    def torch_cache_dir(self) -> Path:
        return self.cache_dir / "torch"

    def ensure_runtime_dirs(self) -> None:
        """Create workspace-local runtime directories safely."""
        for directory in (
            self.raw_footage_dir,
            self.references_dir,
            self.export_dir,
            self.processing_dir,
            self.proxies_dir,
            self.tmp_dir,
            self.overlays_dir,
            self.data_dir,
            self.logs_dir,
            self.config_dir,
            self.assets_dir,
            self.user_music_dir,
            self.hf_cache_dir,
            self.torch_cache_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def apply_runtime_env(self) -> None:
        """Redirect heavy model and temp caches inside workspace root."""
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        if not self.enforce_workspace_caches:
            return
        os.environ.setdefault("HF_HOME", str(self.hf_cache_dir))
        os.environ.setdefault("TORCH_HOME", str(self.torch_cache_dir))
        os.environ["TMP"] = str(self.tmp_dir)
        os.environ["TEMP"] = str(self.tmp_dir)
