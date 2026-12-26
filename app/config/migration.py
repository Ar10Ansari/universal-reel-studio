"""Non-destructive backup and migration utility from legacy input/output to V3 folders."""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from app.config.settings import AppSettings


class MigrationReport(BaseModel):
    """Summary of workspace backup, moved paths, SQLite updates, and cleanup."""

    backup_dir: Path
    files_moved: int = 0
    files_skipped: int = 0
    db_rows_updated: int = 0
    removed_legacy_dirs: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _move_tree_safe(src_dir: Path, dst_dir: Path) -> tuple[int, int]:
    """Move non-overlapping files from src_dir to dst_dir without overwriting existing files."""
    if not src_dir.exists() or not src_dir.is_dir():
        return 0, 0
    moved = 0
    skipped = 0
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            skipped += 1
            continue
        shutil.move(str(item), str(target))
        moved += 1
    return moved, skipped


def _prune_empty_dirs(root: Path) -> bool:
    if not root.exists():
        return True
    if any(p.is_file() for p in root.rglob("*")):
        return False
    shutil.rmtree(root, ignore_errors=False)
    return True


def _rewrite_prefix(value: str, old_prefix: str, new_prefix: str) -> str:
    if value == old_prefix:
        return new_prefix
    if value.startswith(old_prefix + "\\") or value.startswith(old_prefix + "/"):
        return new_prefix + value[len(old_prefix) :]
    return value


def migrate_workspace_layout(
    settings: AppSettings,
    remove_empty_legacy: bool = False,
) -> MigrationReport:
    """Back up config/DB, migrate legacy input/output into raw footage/references/export."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_dir = settings.data_dir / "backups" / f"migration_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    if settings.db_path.exists():
        for suffix in ("", "-wal", "-shm"):
            db_file = Path(str(settings.db_path) + suffix)
            if db_file.exists():
                shutil.copy2(db_file, backup_dir / db_file.name)

    if settings.config_dir.exists():
        shutil.copytree(settings.config_dir, backup_dir / "config", dirs_exist_ok=True)

    settings.ensure_runtime_dirs()

    files_moved = 0
    files_skipped = 0
    notes: list[str] = []

    legacy_input = settings.workspace_root / "input"
    legacy_output = settings.workspace_root / "output"
    legacy_templates = settings.workspace_root / "templates"

    if legacy_input.exists() and legacy_input.resolve() != settings.raw_footage_dir.resolve():
        m, s = _move_tree_safe(legacy_input, settings.raw_footage_dir)
        files_moved += m
        files_skipped += s

    if legacy_output.exists() and legacy_output.resolve() != settings.export_dir.resolve():
        submap = {
            "reels": settings.reels_output_dir,
            "shorts": settings.shorts_output_dir,
            "previews": settings.previews_dir,
            "thumbnails": settings.thumbnails_dir,
        }
        for name, target in submap.items():
            m, s = _move_tree_safe(legacy_output / name, target)
            files_moved += m
            files_skipped += s

        legacy_reports = legacy_output / "reports"
        if legacy_reports.exists():
            for f in sorted(legacy_reports.rglob("*")):
                if not f.is_file():
                    continue
                if "_creative_report." in f.name:
                    dest = settings.creative_reports_dir / f.name
                else:
                    dest = settings.reports_dir / f.relative_to(legacy_reports)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    files_skipped += 1
                else:
                    shutil.move(str(f), str(dest))
                    files_moved += 1

    db_updates = 0
    if settings.db_path.exists():
        in_old = str(legacy_input)
        in_new = str(settings.raw_footage_dir)
        out_old = str(legacy_output)
        out_new = str(settings.export_dir)
        rep_cr_win = f"{out_old}\\reports\\"
        rep_cr_posix = f"{out_old}/reports/"

        with sqlite3.connect(str(settings.db_path)) as conn:
            cur = conn.cursor()

            # 1. Projects (source_folder column + config_json)
            for rowid, src_f, cfg_raw in cur.execute(
                "SELECT rowid, source_folder, config_json FROM projects"
            ).fetchall():
                new_src = _rewrite_prefix(str(src_f), in_old, in_new)
                cfg = json.loads(str(cfg_raw))
                cfg_src = _rewrite_prefix(str(cfg.get("source_folder", "")), in_old, in_new)
                if new_src != src_f or cfg_src != cfg.get("source_folder"):
                    cfg["source_folder"] = cfg_src
                    cur.execute(
                        "UPDATE projects SET source_folder = ?, config_json = ? WHERE rowid = ?",
                        (new_src, json.dumps(cfg), rowid),
                    )
                    db_updates += 1

            # 2. Media assets (source_path column + asset_json)
            for rowid, src_p, asset_raw in cur.execute(
                "SELECT rowid, source_path, asset_json FROM media_assets"
            ).fetchall():
                new_p = _rewrite_prefix(str(src_p), in_old, in_new)
                asset_obj = json.loads(str(asset_raw))
                asset_p = _rewrite_prefix(str(asset_obj.get("source_path", "")), in_old, in_new)
                if new_p != src_p or asset_p != asset_obj.get("source_path"):
                    asset_obj["source_path"] = asset_p
                    cur.execute(
                        "UPDATE media_assets SET source_path = ?, asset_json = ? WHERE rowid = ?",
                        (new_p, json.dumps(asset_obj), rowid),
                    )
                    db_updates += 1

            # 3. Render outputs (artifact_json)
            for rowid, art_raw in cur.execute(
                "SELECT rowid, artifact_json FROM render_outputs"
            ).fetchall():
                art = json.loads(str(art_raw))
                changed = False
                for fld in ("video_path", "thumbnail_path", "preview_path"):
                    val = art.get(fld)
                    if isinstance(val, str):
                        upd = _rewrite_prefix(val, out_old, out_new)
                        if upd != val:
                            art[fld] = upd
                            changed = True
                rp = art.get("report_path")
                if isinstance(rp, str):
                    if "_creative_report." in rp and rp.startswith(out_old):
                        cr_dir = str(settings.creative_reports_dir)
                        upd_rp = rp.replace(rep_cr_win, f"{cr_dir}\\").replace(
                            rep_cr_posix, f"{cr_dir}/"
                        )
                    else:
                        upd_rp = _rewrite_prefix(rp, out_old, out_new)
                    if upd_rp != rp:
                        art["report_path"] = upd_rp
                        changed = True
                if changed:
                    cur.execute(
                        "UPDATE render_outputs SET artifact_json = ? WHERE rowid = ?",
                        (json.dumps(art), rowid),
                    )
                    db_updates += 1

            conn.commit()

    # 4. Reorganize V3 category-first export/<cat>/<proj>/ into export/<proj>/<cat>/
    removed_dirs: list[str] = []
    v3_categories = ("reels", "shorts", "previews", "thumbnails", "reports", "creative_reports")
    v3_moved = 0
    moved_proj_folders: set[str] = set()
    for cat in v3_categories:
        cat_root = settings.export_dir / cat
        if not cat_root.exists() or not cat_root.is_dir():
            continue
        for child in sorted(cat_root.iterdir()):
            if child.is_dir() and child.name.startswith("proj_"):
                target_dir = settings.project_export_dir(child.name) / cat
                m, s = _move_tree_safe(child, target_dir)
                files_moved += m
                files_skipped += s
                v3_moved += m
                if m > 0:
                    moved_proj_folders.add(child.name)
                _prune_empty_dirs(child)
        if remove_empty_legacy and _prune_empty_dirs(cat_root):
            removed_dirs.append(f"export/{cat}")

    if v3_moved > 0 and settings.db_path.exists():
        with sqlite3.connect(str(settings.db_path)) as conn:
            cur = conn.cursor()
            exp_base = str(settings.export_dir)
            for rowid, art_raw in cur.execute(
                "SELECT rowid, artifact_json FROM render_outputs"
            ).fetchall():
                art = json.loads(str(art_raw))
                pid = str(art.get("project_id", ""))
                candidate_pids = set(moved_proj_folders)
                if pid:
                    candidate_pids.add(pid)
                changed = False
                for fld in ("video_path", "thumbnail_path", "preview_path", "report_path"):
                    val = art.get(fld)
                    if not isinstance(val, str):
                        continue
                    for fold_id in candidate_pids:
                        for cat in v3_categories:
                            old_win = f"{exp_base}\\{cat}\\{fold_id}\\"
                            old_posix = f"{exp_base}/{cat}/{fold_id}/"
                            new_win = f"{exp_base}\\{fold_id}\\{cat}\\"
                            new_posix = f"{exp_base}/{fold_id}/{cat}/"
                            if old_win in val:
                                val = val.replace(old_win, new_win)
                                changed = True
                            elif old_posix in val:
                                val = val.replace(old_posix, new_posix)
                                changed = True
                    art[fld] = val
                if changed:
                    cur.execute(
                        "UPDATE render_outputs SET artifact_json = ? WHERE rowid = ?",
                        (json.dumps(art), rowid),
                    )
                    db_updates += 1
            conn.commit()
        notes.append(f"Reorganized {v3_moved} file(s) into per-project export/<project_id>/ layout")

    if remove_empty_legacy:
        for d in (legacy_input, legacy_output, legacy_templates):
            if d.exists() and _prune_empty_dirs(d):
                removed_dirs.append(d.name)
    all_removed = removed_dirs

    notes.append(f"Backed up config & database to {backup_dir}")
    if db_updates:
        notes.append(f"Updated {db_updates} legacy SQLite path record(s)")
    if all_removed:
        notes.append(f"Removed empty legacy folders: {', '.join(all_removed)}")

    return MigrationReport(
        backup_dir=backup_dir,
        files_moved=files_moved,
        files_skipped=files_skipped,
        db_rows_updated=db_updates,
        removed_legacy_dirs=all_removed,
        notes=notes,
    )
