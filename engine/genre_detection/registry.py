"""Data-driven YAML/JSON genre registry supporting custom genres without code edits."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class EditingPreset(BaseModel):
    """Genre-informed default editing guidance."""

    style_preset: str = "balanced_universal"
    avg_cut_sec: float = Field(default=2.5, ge=0.8, le=10.0)
    preferred_transitions: list[str] = Field(default_factory=lambda: ["hard_cut"])
    caption_style: str = "bold_highlight"
    color_grade: str = "natural_balanced"
    hook_strategy: str = "strongest_moment_first"
    music_mood: str = "modern_versatile"
    bpm_range: tuple[int, int] = (95, 128)


class GenreProfile(BaseModel):
    """Extensible definition of a content genre."""

    genre_id: str
    display_name: str
    keywords: list[str] = Field(default_factory=list)
    acoustic_cues: dict[str, float] = Field(default_factory=dict)
    visual_cues: dict[str, float] = Field(default_factory=dict)
    editing_preset: EditingPreset = Field(default_factory=EditingPreset)


class GenreRegistry:
    """Loads and exposes extensible genre profiles from disk."""

    def __init__(self, profiles: dict[str, GenreProfile]) -> None:
        self.profiles = profiles

    @classmethod
    def load_from_directory(
        cls,
        base_dir: Path,
        extra_dirs: Sequence[Path] | None = None,
    ) -> GenreRegistry:
        profiles: dict[str, GenreProfile] = {}
        search_dirs = [base_dir, *(extra_dirs or [])]
        for folder in search_dirs:
            if not folder.exists() or not folder.is_dir():
                continue
            for yaml_file in sorted(folder.glob("*.yaml")) + sorted(folder.glob("*.yml")):
                raw = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
                genres_map = raw.get("genres") or {}
                for genre_id, spec in genres_map.items():
                    if not isinstance(spec, dict):
                        continue
                    profiles[str(genre_id)] = GenreProfile(genre_id=str(genre_id), **spec)
        if "mixed" not in profiles:
            profiles["mixed"] = GenreProfile(genre_id="mixed", display_name="Mixed & Universal")
        return cls(profiles)

    def get_preset(self, genre_id: str) -> EditingPreset:
        profile = self.profiles.get(genre_id) or self.profiles["mixed"]
        return profile.editing_preset
