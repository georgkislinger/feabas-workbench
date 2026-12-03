"""
Where masks live and how they are composed for a project.

    <project>/masks/tissue/<sec>.png        tissue (255) vs background (0) at thumbnail mip
    <project>/masks/folds/<sec>.png         fold mask (255) at fold mip, + <sec>_prob.png
    <project>/masks/structures/<sec>.png    structure mask (255) at structure mip (YOLO-seg)
    <project>/masks/manifest.json           provenance / hand-edited flags
    <project>/thumbnail_align/material_masks/<sec>.png   what FEABAS reads (thumbnail mip)
    <project>/align/material_masks/<sec>.png             optional hi-res masks (alignment mask_mip_level)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .masks import (TissueParams, detect_tissue, compose_material_mask, resize_mask, read_mask, write_mask,
                    LABEL_WRINKLE, LABEL_DEFAULT, LABEL_EXCLUDE, structure_material_mask, mask_stats,
                    footprint_mask, roi_from_tform, border_band, montage_extent)
from .images import imread


class MaskStore:
    def __init__(self, project):
        self.project = project
        self.root = project.root
        self.tissue_dir = project.masks_dir / "tissue"
        self.folds_dir = project.masks_dir / "folds"
        self.structures_dir = project.masks_dir / "structures"
        self.roi_dir = project.masks_dir / "roi"                # FEABAS's own tile-footprint masks
        self.external_dir = project.masks_dir / "external"      # full-resolution copies of imported masks
        self.manifest_file = project.masks_dir / "manifest.json"
        self.thumb_mask_dir = self.root / "thumbnail_align" / "material_masks"
        self.align_mask_dir = self.root / "align" / "material_masks"
        self.thumb_dir = self.root / "thumbnail_align" / "thumbnails"
        self._manifest = None

    # -- manifest ---------------------------------------------------------
    @property
    def manifest(self) -> dict:
        if self._manifest is None:
            if self.manifest_file.is_file():
                try:
                    self._manifest = json.loads(self.manifest_file.read_text(encoding="utf-8"))
                except ValueError:
                    self._manifest = {}
            else:
                self._manifest = {}
        return self._manifest

    def save_manifest(self) -> None:
        self.manifest_file.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_file.write_text(json.dumps(self.manifest, indent=1), encoding="utf-8")

    def is_hand_edited(self, sec: str) -> bool:
        return bool(self.manifest.get(sec, {}).get("hand_edited"))

    def set_hand_edited(self, sec: str, flag: bool) -> None:
        self.manifest.setdefault(sec, {})["hand_edited"] = flag
        self.save_manifest()

    # -- inputs -----------------------------------------------------------
    def thumbnail_path(self, sec: str) -> Path | None:
        for ext in ("png", "jpg", "tif"):
            p = self.thumb_dir / f"{sec}.{ext}"
            if p.is_file():
                return p
        return None

    def thumbnail(self, sec: str) -> np.ndarray | None:
        p = self.thumbnail_path(sec)
        return imread(p) if p else None

    def thumbnail_mip(self) -> int:
        from .configs import ConfigStore
        cs = ConfigStore(self.project.configs_dir, hints=False)
        return int(cs.get("thumbnail", "thumbnail_mip_level", 2))

    def thumbnail_shape(self, sec: str) -> tuple[int, int] | None:
        """(height, width) of the thumbnail, from its header."""
        p = self.thumbnail_path(sec)
        if p is None:
            return None
        try:
            from PIL import Image
            with Image.open(p) as im:
                return im.size[1], im.size[0]
        except Exception:  # noqa: BLE001
            img = imread(p)
            return img.shape[:2]

    def _thumbnail_time(self, sec: str) -> float:
        p = self.thumbnail_path(sec)
        try:
            return p.stat().st_mtime if p else 0.0
        except OSError:
            return 0.0

    def older_than_thumbnail(self, path: Path, sec: str) -> bool:
        """A mask made from an earlier thumbnail of the section (the thumbnails were made again since)."""
        try:
            return Path(path).stat().st_mtime + 1 < self._thumbnail_time(sec)
        except OSError:
            return False

    def tissue_is_stale(self, sec: str) -> bool:
        p = self.tissue_dir / f"{sec}.png"
        return p.is_file() and self.older_than_thumbnail(p, sec)

    def folds_are_stale(self, sec: str) -> bool:
        """Fold masks detected on thumbnails that have been replaced since (finer-mip detections are kept)."""
        p = self.folds_dir / f"{sec}.png"
        if not p.is_file():
            return False
        fm = self.fold_mip(sec)
        if fm is not None and fm < self.thumbnail_mip():
            return False                       # made from the stitched sections, not from the thumbnails
        return self.older_than_thumbnail(p, sec)

    def sections_with_thumbnails(self) -> list[str]:
        return [s for s in self.project.section_names() if self.thumbnail_path(s)]

    def fold_mask(self, sec: str) -> np.ndarray | None:
        p = self.folds_dir / f"{sec}.png"
        return read_mask(p) > 0 if p.is_file() else None

    def fold_prob(self, sec: str) -> np.ndarray | None:
        p = self.folds_dir / f"{sec}_prob.png"
        return read_mask(p) if p.is_file() else None

    def fold_stats(self) -> dict:
        """masks/folds/fold_stats.json: section -> {fold_pct, shape, mip} of its latest fold detection."""
        p = self.folds_dir / "fold_stats.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                return d if isinstance(d, dict) else {}
            except ValueError:
                pass
        return {}

    def fold_mip(self, sec: str | None = None) -> int | None:
        """
        Mip level the fold mask of *sec* was detected at; without a section, or for one with no entry
        (the file used to be rewritten with only the sections of the latest run), the finest of all.
        """
        d = self.fold_stats()
        if sec is not None and isinstance(d.get(sec), dict):
            return int(d[sec].get("mip", 0))
        mips = [int(v.get("mip", 0)) for v in d.values() if isinstance(v, dict)]
        return min(mips) if mips else None

    def note_folds(self, sec: str, mask: np.ndarray, mip: int) -> None:
        """Record a fold mask written to masks/folds by other means than the fold worker (its mip level counts)."""
        d = self.fold_stats()
        d[sec] = {"fold_pct": float(100.0 * np.asarray(mask).astype(bool).mean()), "shape": list(np.shape(mask)[:2]),
                  "mip": int(mip)}
        self.folds_dir.mkdir(parents=True, exist_ok=True)
        (self.folds_dir / "fold_stats.json").write_text(json.dumps(dict(sorted(d.items())), indent=1), encoding="utf-8")

    def structure_mask(self, sec: str) -> np.ndarray | None:
        p = self.structures_dir / f"{sec}.png"
        return read_mask(p) > 0 if p.is_file() else None

    def structure_mip(self, sec: str) -> int | None:
        """Mip level the structure mask of *sec* was detected at (from masks/structures/<sec>.json)."""
        p = self.structures_dir / f"{sec}.json"
        if p.is_file():
            try:
                return int(json.loads(p.read_text(encoding="utf-8")).get("mip"))
            except (ValueError, TypeError, AttributeError):
                pass
        return None

    # -- section geometry ---------------------------------------------------
    def section_shape_at(self, sec: str, mip: int, thumb_shape: tuple[int, int] | None = None) -> tuple[int, int] | None:
        """
        (height, width) of the section at *mip* on the thumbnail's grid: thumbnail size * 2**(thumbnail mip - mip).
        A stitched montage is rendered as whole tiles, so a level read from the stitched sections is padded
        on the right and bottom; this is the part of it that is the section.
        """
        if thumb_shape is None:
            thumb_shape = self.thumbnail_shape(sec)
            if thumb_shape is None:
                return None
        f = 2.0 ** (self.thumbnail_mip() - int(mip))
        return int(round(thumb_shape[0] * f)), int(round(thumb_shape[1] * f))

    def on_section_grid(self, arr: np.ndarray, mip: int | None, sec: str, shape: tuple[int, int],
                        thumb_shape: tuple[int, int] | None = None) -> np.ndarray:
        """
        Resample a mask made at *mip* to *shape* on the thumbnail's grid. A mask made on a stitched
        montage level covers the padded tile grid: only its top-left part, the section, is resampled,
        so it is not stretched (which shifts its content by up to a render tile).
        """
        arr = np.asarray(arr)
        if mip is not None:
            exp = self.section_shape_at(sec, mip, thumb_shape)
            if exp is not None and (arr.shape[0] > exp[0] + 1 or arr.shape[1] > exp[1] + 1):
                out = np.zeros(exp + arr.shape[2:], arr.dtype)
                h, w = min(exp[0], arr.shape[0]), min(exp[1], arr.shape[1])
                out[:h, :w] = arr[:h, :w]
                arr = out
        return resize_mask(arr, shape)

    def folds_at(self, sec: str, shape: tuple[int, int], thumb_shape: tuple[int, int] | None = None) -> np.ndarray | None:
        """Fold mask (bool) of a section at *shape* on the thumbnail's grid; an imported one is preferred."""
        ext = self.external_mask("folds", sec)
        if ext is not None:
            src, mip = ext, self.external_mip("folds")
        else:
            src, mip = self.fold_mask(sec), self.fold_mip(sec)
        if src is None:
            return None
        return self.on_section_grid(np.asarray(src).astype(np.uint8), mip, sec, shape, thumb_shape) > 0

    def fold_prob_at(self, sec: str, shape: tuple[int, int]) -> np.ndarray | None:
        pr = self.fold_prob(sec)
        return None if pr is None else self.on_section_grid(pr, self.fold_mip(sec), sec, shape)

    def structures_at(self, sec: str, shape: tuple[int, int], thumb_shape: tuple[int, int] | None = None) -> np.ndarray | None:
        st = self.structure_mask(sec)
        if st is None:
            return None
        return self.on_section_grid(st.astype(np.uint8), self.structure_mip(sec), sec, shape, thumb_shape) > 0

    def tissue_mask(self, sec: str) -> np.ndarray | None:
        p = self.tissue_dir / f"{sec}.png"
        return read_mask(p) > 0 if p.is_file() else None

    def material_mask(self, sec: str) -> np.ndarray | None:
        p = self.thumb_mask_dir / f"{sec}.png"
        return read_mask(p) if p.is_file() else None

    # -- the imaged area ----------------------------------------------------
    def roi_mask(self, sec: str) -> np.ndarray | None:
        """
        FEABAS's own mask of the stitched tile footprint (tissue where it says 0).

        The thumbnail step writes it to thumbnail_align/material_masks and never rewrites an
        existing file, so the first time the workbench is about to replace one it keeps a copy
        under masks/roi. That copy is the base for 'everything imaged is tissue': it comes from
        the tile bounding boxes, so a black fold reaching the section edge stays inside it.
        """
        p = self.roi_dir / f"{sec}.png"
        if p.is_file():
            m = read_mask(p)
            shape = self.thumbnail_shape(sec)
            if shape is None or (m.shape[:2] == tuple(shape) and not self.older_than_thumbnail(p, sec)):
                return m == LABEL_DEFAULT
            p.unlink()                         # kept for thumbnails that have been made again since
        src = self.thumb_mask_dir / f"{sec}.png"
        if src.is_file() and not self.manifest.get(sec, {}).get("composed"):
            m = read_mask(src)
            write_mask(p, m)
            return m == LABEL_DEFAULT
        return None

    def backup_roi(self, sec: str) -> bool:
        """Keep FEABAS's default mask before anything overwrites it. True if one is now stored."""
        return self.roi_mask(sec) is not None

    def tform_path(self, sec: str) -> Path:
        return self.root / "stitch" / "tform" / f"{sec}.h5"

    def default_tissue(self, sec: str) -> np.ndarray | None:
        """
        The imaged area, best source first:

        1. FEABAS's own mask, kept under masks/roi the first time we replaced one;
        2. the stitched tile boxes read from stitch/tform/<sec>.h5 - the same geometry
           FEABAS uses, so a black fold reaching the section edge stays inside;
        3. the convex hull of the image data, when there is no montage geometry at all.
        """
        roi = self.roi_mask(sec)
        if roi is not None:
            return roi
        img = self.thumbnail(sec)
        if img is None:
            return None
        roi = roi_from_tform(self.tform_path(sec), img.shape[:2])
        if roi is not None:
            write_mask(self.roi_dir / f"{sec}.png", np.where(roi, LABEL_DEFAULT, LABEL_EXCLUDE).astype(np.uint8))
            return roi
        return footprint_mask(img)

    # -- computation --------------------------------------------------------
    def compute_tissue(self, sec: str, params: TissueParams, save: bool = True) -> tuple[np.ndarray, float] | None:
        img = self.thumbnail(sec)
        if img is None:
            return None
        m, thr = detect_tissue(img, params, roi=self.default_tissue(sec))
        if save:
            write_mask(self.tissue_dir / f"{sec}.png", (m * 255).astype(np.uint8))
        return m, thr

    def ensure_tissue(self, sec: str, params: TissueParams) -> bool:
        """
        Make sure masks/tissue fits the current thumbnail before composing: computed when missing
        or older than the thumbnail; an imported tissue mask is resampled from its full-resolution
        copy instead of being replaced by a computed one. True if it was (re)made.
        """
        if self.tissue_mask(sec) is not None and not self.tissue_is_stale(sec):
            return False
        ext = self.external_mask("tissue", sec)
        shape = self.thumbnail_shape(sec)
        if ext is not None and shape is not None:
            small = self.on_section_grid((ext > 0).astype(np.uint8), self.external_mip("tissue"), sec, shape, shape)
            write_mask(self.tissue_dir / f"{sec}.png", ((small > 0) * 255).astype(np.uint8))
            return True
        return self.compute_tissue(sec, params, save=True) is not None

    # -- external masks -------------------------------------------------------
    def _ext_meta(self) -> dict:
        p = self.external_dir / "mips.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return {}

    def external_mip(self, kind: str) -> int | None:
        v = self._ext_meta().get(kind)
        return int(v) if v is not None else None

    def external_mask(self, kind: str, sec: str) -> np.ndarray | None:
        p = self.external_dir / kind / f"{sec}.png"
        return read_mask(p) if p.is_file() else None

    def hires_mip(self) -> int | None:
        """Finest mip at which some mask source exists below the thumbnail mip."""
        tm = self.thumbnail_mip()
        cands = [m for m in (self.external_mip("tissue"), self.external_mip("folds"), self.fold_mip()) if m is not None and m < tm]
        return min(cands) if cands else None

    @staticmethod
    def match_files_to_sections(folder: Path, sections: list[str]) -> dict[str, Path]:
        """Section name -> file. Exact stem match first, then by the trailing number, then by sorted order."""
        import re
        files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".tif", ".tiff", ".jpg"))
        by_stem = {p.stem: p for p in files}
        out: dict[str, Path] = {}
        for sec in sections:
            if sec in by_stem:
                out[sec] = by_stem[sec]
        if len(out) == len(sections) or not sections:
            return out

        def last_num(txt):
            m = re.findall(r"\d+", txt)
            return int(m[-1]) if m else None

        by_num: dict[int, Path] = {}
        for p in files:
            n = last_num(p.stem)
            if n is not None and n not in by_num:
                by_num[n] = p
        for sec in sections:
            if sec in out:
                continue
            n = last_num(sec)
            if n is not None and n in by_num:
                out[sec] = by_num[n]
        if out:
            return out
        if len(files) == len(sections):
            return dict(zip(sections, files))
        return out

    def import_external(self, folder: Path, mip: int, kind: str, sections: list[str],
                        progress=None, cancelled=None) -> dict:
        """
        Import masks made elsewhere. kind:
          'tissue'   nonzero = tissue          -> masks/tissue (thumbnail mip) + full copy in masks/external/tissue
          'folds'    nonzero = fold            -> masks/folds  (thumbnail mip) + full copy in masks/external/folds
          'material' FEABAS labels as they are -> thumbnail_align/material_masks (+ align/material_masks if finer)
        Masks are assumed to sit in the stitched-section space at the given mip; they are resampled (nearest)
        to the thumbnail size. Returns {imported: [...], missing: [...], mip: mip}.
        """
        tm = self.thumbnail_mip()
        files = self.match_files_to_sections(Path(folder), sections)
        imported, missing, warnings = [], [], []
        meta = self._ext_meta()
        for i, sec in enumerate(sections, 1):
            if cancelled and cancelled():
                break
            f = files.get(sec)
            img = self.thumbnail(sec)
            if f is None or img is None:
                missing.append(sec)
                if progress:
                    progress(i, len(sections), f"{sec}: no file/thumbnail")
                continue
            m = read_mask(f)
            th, tw = img.shape[:2]
            exp_h, exp_w = th * 2 ** (tm - mip), tw * 2 ** (tm - mip)
            # larger is fine up to a point: masks made on stitched montage levels are padded to whole render tiles
            if (m.shape[0] < 0.9 * exp_h or m.shape[1] < 0.9 * exp_w
                    or m.shape[0] > 2 * exp_h or m.shape[1] > 2 * exp_w):
                warnings.append(f"{sec}: mask {m.shape[1]}x{m.shape[0]} vs expected ~{exp_w:.0f}x{exp_h:.0f} at mip{mip}; check the mip level")
            small = self.on_section_grid(m, mip, sec, (th, tw), (th, tw))
            if kind == "tissue":
                write_mask(self.tissue_dir / f"{sec}.png", (small > 0).astype(np.uint8) * 255)
                write_mask(self.external_dir / "tissue" / f"{sec}.png", (m > 0).astype(np.uint8) * 255)
            elif kind == "folds":
                write_mask(self.folds_dir / f"{sec}.png", (small > 0).astype(np.uint8) * 255)
                write_mask(self.external_dir / "folds" / f"{sec}.png", (m > 0).astype(np.uint8) * 255)
                self.note_folds(sec, small > 0, tm)        # masks/folds now holds a thumbnail-mip mask
            else:
                if mip < tm:                # the fine copy must be the section on the thumbnail grid, not the padded tile grid
                    m = self.on_section_grid(m, mip, sec, self.section_shape_at(sec, mip, (th, tw)), (th, tw))
                for arr in (small, m):      # FEABAS needs at least a rim of excluded pixels
                    arr[0, :] = LABEL_EXCLUDE; arr[-1, :] = LABEL_EXCLUDE; arr[:, 0] = LABEL_EXCLUDE; arr[:, -1] = LABEL_EXCLUDE
                write_mask(self.thumb_mask_dir / f"{sec}.png", small)
                if mip < tm:
                    write_mask(self.align_mask_dir / f"{sec}.png", m)
                self.manifest.setdefault(sec, {}).update({"hand_edited": True, "imported": str(f), "composed": time.time()})
            imported.append(sec)
            if progress:
                progress(i, len(sections), sec)
        if kind in ("tissue", "folds"):
            meta[kind] = int(mip)
            self.external_dir.mkdir(parents=True, exist_ok=True)
            (self.external_dir / "mips.json").write_text(json.dumps(meta), encoding="utf-8")
        self.save_manifest()
        return {"imported": imported, "missing": missing, "mip": int(mip), "warnings": warnings, "kind": kind}

    # -- composition ----------------------------------------------------------
    def _tissue_at(self, sec: str, shape: tuple[int, int], thumb_shape: tuple[int, int] | None = None) -> np.ndarray:
        """Tissue mask resampled to *shape*, preferring the full-resolution external copy."""
        ext = self.external_mask("tissue", sec)
        if ext is not None:
            return self.on_section_grid((ext > 0).astype(np.uint8), self.external_mip("tissue"), sec, shape, thumb_shape) > 0
        src = self.tissue_mask(sec)
        if src is None:
            src = self.default_tissue(sec)
        if src is None:
            src = np.ones(shape, bool)
        return resize_mask(np.asarray(src).astype(np.uint8), shape) > 0

    def thumbnail_nm_per_px(self, sec: str) -> float:
        """Resolution of the thumbnail, measured against the montage rather than assumed."""
        v = self.project.state.volume
        img = self.thumbnail(sec)
        ext = montage_extent(self.tform_path(sec))
        if img is not None and ext and img.shape[1]:
            return float(v.pixel_size_nm) * ext[0] / float(img.shape[1])
        return float(v.pixel_size_nm) * 2 ** self.thumbnail_mip()

    def compose(self, sec: str, use_folds: bool = True, fold_label: int = LABEL_WRINKLE,
                structure_mode: str = "off", structure_dilate: int = 0,
                write_hires: bool = False, clip_folds: bool = True,
                margin_px: int = 0, margin_label: int = LABEL_EXCLUDE) -> dict | None:
        """
        Build the single material mask FEABAS reads (grey labels: 0 tissue, 255 outside,
        fold_label folds, 150 low-weight background). The thumbnail-mip version goes to
        thumbnail_align/material_masks; with write_hires a finer version at hires_mip()
        goes to align/material_masks (alignment_configs meshing.mask_mip_level must match).
        """
        img = self.thumbnail(sec)
        if img is None:
            return None
        self.backup_roi(sec)          # before this section's FEABAS default mask is overwritten
        shape = img.shape[:2]

        dropped = {"fold_px": 0, "outside_px": 0}

        def build(target_shape, dil_scale=1):
            tissue = self._tissue_at(sec, target_shape, shape)
            extra = None
            m = int(round(margin_px * dil_scale))
            if m > 0:
                band = border_band(tissue, m)
                if margin_label == LABEL_EXCLUDE:
                    tissue = tissue & ~band      # the band is simply outside: not meshed, not rendered
                else:
                    extra = {int(margin_label): band}   # kept and rendered, but never matched
            folds = self.folds_at(sec, target_shape, shape) if use_folds else None
            if folds is not None and target_shape == shape and clip_folds:
                # folds only get their label inside the tissue: count what the tissue mask swallows
                dropped["fold_px"] = int(folds.sum())
                dropped["outside_px"] = int((folds & ~tissue).sum())
            mat = compose_material_mask(tissue, folds, fold_label, extra=extra, clip_folds=clip_folds)
            if structure_mode != "off":
                st = self.structures_at(sec, target_shape, shape)
                if st is not None:
                    mat = structure_material_mask(mat, st, int(structure_dilate * dil_scale))
            return mat, folds is not None

        mat, has_folds = build(shape)
        write_mask(self.thumb_mask_dir / f"{sec}.png", mat)
        info = {"section": sec, "stats": mask_stats(mat), "hires": False,
                "folds_outside_tissue": (dropped["outside_px"] / dropped["fold_px"]) if dropped["fold_px"] else 0.0}
        hm = self.hires_mip() if write_hires else None
        if hm is not None:
            f = 2 ** (self.thumbnail_mip() - hm)
            hi_shape = (shape[0] * f, shape[1] * f)
            mat_hi, _ = build(hi_shape, f)
            write_mask(self.align_mask_dir / f"{sec}.png", mat_hi)
            info["hires"] = True
            info["hires_mip"] = hm
        else:
            p = self.align_mask_dir / f"{sec}.png"
            if p.is_file() and not self.is_hand_edited(sec):
                p.unlink()
        self.manifest.setdefault(sec, {}).update({"composed": time.time(), "hand_edited": False,
                                                  "folds": has_folds, "structure_mode": structure_mode})
        self.save_manifest()
        return info

    def restore_default_mask(self, sec: str) -> bool:
        """
        Back to the FEABAS default: everything with data is tissue.

        Also drops what the workbench computed for this section (tissue mask, fold mask
        and probability, the higher-resolution copy) and clears the hand-edited flag, so
        a later 'Compose' starts from scratch instead of resurrecting the old result.
        """
        img = self.thumbnail(sec)
        if img is None:
            return False
        tissue = self.default_tissue(sec)
        if tissue is None:
            return False
        write_mask(self.thumb_mask_dir / f"{sec}.png", compose_material_mask(tissue))
        for p in (self.align_mask_dir / f"{sec}.png", self.tissue_dir / f"{sec}.png",
                  self.folds_dir / f"{sec}.png", self.folds_dir / f"{sec}_prob.png"):
            if p.is_file():
                p.unlink()
        self.manifest.setdefault(sec, {}).update({"hand_edited": False, "composed": time.time(),
                                                  "folds": False, "restored": True})
        self.save_manifest()
        return True
