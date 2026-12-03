"""
FEABAS YAML configuration handling.

FEABAS merges ``default_<name>.yaml`` (from its default configuration folder)
with ``<workdir>/configs/<name>.yaml`` (user overrides, may be partial). This
module gives the GUI one merged view, tracks which keys are overridden, saves
back only the differences, and harvests the inline comments of the default
files as per-key hints so the settings editor can explain every field.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES = {
    "stitching": "stitching_configs.yaml",
    "thumbnail": "thumbnail_configs.yaml",
    "alignment": "alignment_configs.yaml",
    "material": "material_table.yaml",
}

# when each setting last changed (ConfigStore.save keeps it; see ConfigStore.changed_keys)
CHANGES_FILE = ".workbench_setting_changes.json"
# settings that only decide how fast or in how many pieces a step runs, never what it produces
RESOURCE_KEYS = frozenset({"num_workers", "cache_size", "cache_capacity", "max_tile_per_job",
                           "parallel_within_section", "num_overlaps_per_job", "batch_size"})


class ConfigError(RuntimeError):
    pass


# ----------------------------------------------------------------------
# yaml helpers
# ----------------------------------------------------------------------

def load_yaml(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{path.name}: {e}") from e
    return data if isinstance(data, dict) else {}


def dump_yaml(path: Path, data: dict, header: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, allow_unicode=True)
    if header:
        text = "".join(f"# {ln}\n" for ln in header.splitlines()) + text
    path.write_text(text, encoding="utf-8")


def _flatten(data, prefix: str = "") -> dict:
    """{"a": {"b": 1}} -> {"a.b": 1}; an empty mapping is a value of its own."""
    out = {}
    for k, v in (data or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def deep_diff(base: dict, current: dict) -> dict:
    """Keys in *current* that differ from *base* (nested)."""
    out: dict = {}
    for k, v in current.items():
        if k not in base:
            out[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(base[k], dict):
            sub = deep_diff(base[k], v)
            if sub:
                out[k] = sub
        elif v != base[k]:
            out[k] = copy.deepcopy(v)
    return out


def flatten(data: dict, prefix: str = "") -> list[tuple[str, Any]]:
    out = []
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.extend(flatten(v, key))
        else:
            out.append((key, v))
    return out


def get_dotted(data: dict, dotted: str, default=None):
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_dotted(data: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    cur = data
    for p in parts[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def del_dotted(data: dict, dotted: str) -> None:
    parts = dotted.split(".")
    cur = data
    stack = []
    for p in parts[:-1]:
        if not isinstance(cur, dict) or p not in cur:
            return
        stack.append((cur, p))
        cur = cur[p]
    if isinstance(cur, dict):
        cur.pop(parts[-1], None)
    # prune empty parents
    for parent, key in reversed(stack):
        if isinstance(parent.get(key), dict) and not parent[key]:
            del parent[key]


# ----------------------------------------------------------------------
# hints from comments in the default yaml files
# ----------------------------------------------------------------------

def harvest_hints(path: Path) -> dict[str, str]:
    """Map dotted key -> inline/preceding comment from a YAML file."""
    hints: dict[str, str] = {}
    if not Path(path).is_file():
        return hints
    stack: list[tuple[int, str]] = []   # (indent, key)
    pending: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            pending = []
            continue
        stripped = raw.lstrip()
        indent = len(raw) - len(stripped)
        if stripped.startswith("#"):
            pending.append(stripped.lstrip("#").strip())
            continue
        m = re.match(r"([A-Za-z0-9_\-]+)\s*:\s*(.*)$", stripped)
        if not m:
            continue
        key, rest = m.group(1), m.group(2)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        dotted = ".".join([k for _, k in stack] + [key])
        comment = ""
        if "#" in rest:
            comment = rest.split("#", 1)[1].strip()
        text = " ".join([c for c in pending if c] + ([comment] if comment else []))
        if text:
            hints[dotted] = text
        pending = []
        stack.append((indent, key))
    return hints


# curated hints for keys whose default comments are terse or missing
EXTRA_HINTS = {
    "stitching.section_thickness": "Section thickness in nm. Used to pick working mip levels so xy resolution is close to z.",
    "stitching.matching.num_workers": "Parallel processes for tile matching. Each caches images; lower if RAM is tight.",
    "stitching.rendering.driver": "'image' writes PNG tiles per section (simple, VAST-friendly); 'neuroglancer_precomputed' writes a TensorStore volume (faster downstream).",
    "stitching.rendering.loader_settings.apply_CLAHE": "Contrast-limited histogram equalisation during rendering. Usually leave on; turn off if you did your own histogram matching and want the raw look.",
    "stitching.rendering.loader_settings.inverse": "Invert grey values while rendering (BSE images are often acquired inverted).",
    "thumbnail.thumbnail_mip_level": "Mip level of thumbnails (each level halves resolution). Aim for roughly 500-2000 px thumbnails; larger ones make coarse matching very slow.",
    "thumbnail.downsample.thumbnail_highpass": "High-pass before downsampling to enhance somata. Rule of thumb: on for SE images, off for BSE images or very small mip levels.",
    "thumbnail.alignment.compare_distance": "How many neighbouring sections to match (1 = immediate neighbours only). 2 makes the stack more robust to a bad section.",
    "alignment.matching.working_mip_level": "Resolution for fine matching. Pick the mip whose xy pixel size is closest to the section thickness.",
    "alignment.meshing.mesh_size": "Mesh spacing at mip0 pixels. Finer meshes follow local distortions but can overfit real z change.",
    "alignment.meshing.mask_mip_level": "Mip level of the masks in align/material_masks (the fold/tissue masks written by the Masks step).",
    "alignment.optimization.chunk_settings.chunked_to_depth": "0 = sliding window over the whole stack; >0 = align chunks first, then chunks against each other.",
    "alignment.rendering.tile_size": "Output tile size (px) for PNG rendering. 4096 is fine for VAST.",
    "alignment.tensorstore_rendering.driver": "Neuroglancer precomputed is the recommended big-data output.",
}


# ----------------------------------------------------------------------
# config store
# ----------------------------------------------------------------------

@dataclass
class ConfigDoc:
    kind: str                      # stitching | thumbnail | alignment | material
    default_path: Path
    user_path: Path
    defaults: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)
    hints: dict = field(default_factory=dict)

    @property
    def merged(self) -> dict:
        return deep_merge(self.defaults, self.overrides)

    def is_overridden(self, dotted: str) -> bool:
        return get_dotted(self.overrides, dotted, _MISSING) is not _MISSING

    def set(self, dotted: str, value) -> None:
        if value == get_dotted(self.defaults, dotted, _MISSING):
            del_dotted(self.overrides, dotted)
        else:
            set_dotted(self.overrides, dotted, value)

    def reset(self, dotted: str) -> None:
        del_dotted(self.overrides, dotted)

    def hint(self, dotted: str) -> str:
        return EXTRA_HINTS.get(f"{self.kind}.{dotted}") or self.hints.get(dotted, "")


_MISSING = object()


class ConfigStore:
    """All four FEABAS config documents of a project."""

    def __init__(self, configs_dir: Path, hints: bool = True):
        self.configs_dir = Path(configs_dir)
        self.docs: dict[str, ConfigDoc] = {}
        self._hints = hints
        self.reload()

    def reload(self) -> None:
        self.docs = {}
        for kind, name in CONFIG_FILES.items():
            dpath = self.configs_dir / f"default_{name}"
            upath = self.configs_dir / name
            doc = ConfigDoc(kind, dpath, upath)
            doc.defaults = load_yaml(dpath)
            doc.overrides = load_yaml(upath)
            doc.hints = harvest_hints(dpath) if self._hints else {}
            self.docs[kind] = doc

    def __getitem__(self, kind: str) -> ConfigDoc:
        return self.docs[kind]

    def save(self, kind: str | None = None) -> None:
        """
        Write the overrides that changed, and record which settings changed (changed_keys). A
        file is only rewritten when its content changes, so pressing Apply with nothing changed
        leaves it and every output alone. When every override is removed the file is kept as
        ``{}`` rather than deleted: going back to the defaults is a change too (and FEABAS fails
        on an empty override file, which parses to None, but reads ``{}`` fine).
        """
        for k, doc in self.docs.items():
            if kind and k != kind:
                continue
            if not doc.user_path.is_file():
                if doc.overrides:
                    self._write(doc)
                    self._record_changes(doc, {})
                continue
            try:
                current = yaml.safe_load(doc.user_path.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                current = None
            if not isinstance(current, dict) or current != doc.overrides:
                self._write(doc)
                self._record_changes(doc, current if isinstance(current, dict) else {})

    @staticmethod
    def _write(doc: ConfigDoc) -> None:
        dump_yaml(doc.user_path, doc.overrides,
                  header=f"Project overrides for {doc.default_path.name}; unspecified keys use the defaults.")

    # -- which settings changed when -------------------------------------
    # A config file holds the settings of several steps (the thumbnail config also has the coarse
    # alignment's), so its time says only that *something* changed. Each save records which
    # settings it changed, so a step can be judged by the settings that decide its results.

    def _changes_path(self) -> Path:
        return self.configs_dir / CHANGES_FILE

    def _read_changes(self) -> dict | None:
        """The record of setting changes; None when there is none (a project from before 0.3.6)."""
        path = self._changes_path()
        try:
            st = path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
            cached = getattr(self, "_changes_cache", None)
            if cached is not None and cached[0] == stamp:      # a scan asks once per step
                return copy.deepcopy(cached[1])
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        self._changes_cache = (stamp, data)
        return copy.deepcopy(data)

    def _record_changes(self, doc: ConfigDoc, old: dict) -> None:
        data = self._read_changes()
        now = time.time()
        if data is None:
            # the first record: what the files hold now is the baseline, older changes are unknown
            data = {}
            for other in self.docs.values():
                if other is not doc and other.user_path.is_file():
                    data[other.kind] = {"file_mtime": other.user_path.stat().st_mtime, "keys": {}}
        before, after = _flatten(old), _flatten(doc.overrides)
        entry = data.setdefault(doc.kind, {"keys": {}})
        keys = entry.setdefault("keys", {})
        for key in set(before) | set(after):
            if before.get(key, _MISSING) != after.get(key, _MISSING):
                keys[key] = now
        entry["file_mtime"] = doc.user_path.stat().st_mtime
        tmp = self._changes_path().with_name(CHANGES_FILE + ".tmp")
        try:
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self._changes_path())
        except OSError:
            pass

    def changed_keys(self, kind: str, since: float, prefixes=(), exclude=()) -> list[str]:
        """
        Settings of *kind* that decide results and changed after *since*: only those under
        *prefixes* (all when empty) and not under *exclude*; worker counts, cache sizes and the
        like (RESOURCE_KEYS) never count. ``["*"]`` when the file was edited outside the workbench
        after the last recorded save, so which settings changed is unknown.
        """
        path = self.docs[kind].user_path
        if not path.is_file():
            return []
        data = self._read_changes()
        if data is None:
            return []                  # no record yet: changes before 0.3.6 are not judged
        mtime = path.stat().st_mtime
        entry = data.get(kind)
        if not isinstance(entry, dict) or abs(float(entry.get("file_mtime", 0)) - mtime) > 1:
            return ["*"] if mtime > since else []
        out = []
        for key, t in sorted(entry.get("keys", {}).items()):
            if float(t) <= since or key.rsplit(".", 1)[-1] in RESOURCE_KEYS:
                continue
            if prefixes and not any(key == p or key.startswith(p + ".") for p in prefixes):
                continue
            if any(key == e or key.startswith(e + ".") for e in exclude):
                continue
            out.append(key)
        return out

    def get(self, kind: str, dotted: str, default=None):
        return get_dotted(self.docs[kind].merged, dotted, default)

    def set(self, kind: str, dotted: str, value) -> None:
        self.docs[kind].set(dotted, value)

    def modified_time(self, kind: str) -> float:
        p = self.docs[kind].user_path
        return p.stat().st_mtime if p.is_file() else 0.0


# ----------------------------------------------------------------------
# convenience: resolutions and mips
# ----------------------------------------------------------------------

def mip_resolution(pixel_size_nm: float, mip: int) -> float:
    return float(pixel_size_nm) * (2 ** int(mip))


def suggest_working_mip(pixel_size_nm: float, section_thickness_nm: float) -> int:
    """FEABAS rule: mip whose xy resolution is closest to (but not above) the section thickness."""
    import math
    if pixel_size_nm <= 0 or section_thickness_nm <= 0:
        return 2
    return max(0, int(math.floor(math.log2(section_thickness_nm / pixel_size_nm))))


def suggest_thumbnail_mip(section_w_px: float, section_h_px: float, target_px: float = 1000.0) -> int:
    """Mip level that brings the longer section side to about target_px."""
    import math
    longest = max(float(section_w_px), float(section_h_px), 1.0)
    return max(0, int(round(math.log2(longest / target_px))))


def set_thumbnail_mip(cs: "ConfigStore", mip: int, highpass: bool | None = None) -> bool:
    """
    Set the thumbnail mip level consistently with the high-pass filter.

    FEABAS builds high-pass filtered thumbnails from a coarser intermediate mip level and asserts
    that this level is *below* the thumbnail mip (``highpass_inter_mip_lvl < thumbnail_mip_lvl``).
    At mip 0 no such level exists and the thumbnail step dies with an AssertionError, so the
    high-pass is switched off there. Returns True when it had to be switched off.

    ``meshing.mask_mip_level`` is deliberately left alone: FEABAS only reads it for the
    higher-resolution masks in align/material_masks (the thumbnail masks always use the thumbnail
    resolution), and those masks keep their own mip level whatever the thumbnails do. Setting it
    to the thumbnail mip made FEABAS read existing high-resolution masks at the wrong scale.
    """
    mip = int(mip)
    cs.set("thumbnail", "thumbnail_mip_level", mip)
    if highpass is None:
        highpass = bool(cs.get("thumbnail", "downsample.thumbnail_highpass", True))
    forced_off = mip <= 0 and highpass
    cs.set("thumbnail", "downsample.thumbnail_highpass", False if forced_off else bool(highpass))
    return forced_off


# the mip levels the workbench fills in from the pixel size and section size: (config kind, key, label)
SUGGESTED_MIPS = (("thumbnail", "thumbnail_mip_level", "thumbnail mip"),
                  ("alignment", "matching.working_mip_level", "fine-alignment working mip"))


def apply_suggested_mips(cs: "ConfigStore", suggested: dict, thumbnail_mip: int, working_mip: int) -> tuple[dict, list[str]]:
    """
    Fill in the suggested thumbnail and working mip levels, but never over a value the user chose.

    *suggested* records what the workbench set last time ({"thumbnail.thumbnail_mip_level": 5, ...}).
    A key is updated when it still has FEABAS's default or still holds the value the workbench put
    there; anything else was changed by hand and is kept (a note says what would have been
    suggested). Returns the updated record and the notes.
    """
    record = dict(suggested or {})
    notes: list[str] = []
    wanted = {"thumbnail.thumbnail_mip_level": int(thumbnail_mip), "alignment.matching.working_mip_level": int(working_mip)}
    for kind, key, label in SUGGESTED_MIPS:
        name = f"{kind}.{key}"
        value = wanted[name]
        current = cs.get(kind, key, None)
        mine = not cs[kind].is_overridden(key) or (name in record and current == record[name])
        if not mine:
            if current != value:
                notes.append(f"kept your {label} {current} (suggested for this data: {value})")
            continue
        if kind == "thumbnail":
            if set_thumbnail_mip(cs, value):
                notes.append("thumbnail mip 0: the high-pass filter is switched off (FEABAS needs a coarser level to build it from)")
        else:
            cs.set(kind, key, value)
        record[name] = value
    return record, notes


def apply_render_resolution(cs: "ConfigStore", suggested: dict, resolution_nm: float | None) -> tuple[dict, list[str]]:
    """
    Sections whose pixel sizes differ are rendered onto one grid, Stitching → rendering.resolution.
    Set it to *resolution_nm*, or with None (the sections share one pixel size) take back a value the
    workbench set earlier; a value chosen by hand is kept. Same record as apply_suggested_mips.
    """
    name, key = "stitching.rendering.resolution", "rendering.resolution"
    record = dict(suggested or {})
    notes: list[str] = []
    current = cs.get("stitching", key, None)
    mine = not cs["stitching"].is_overridden(key) or (name in record and current == record[name])
    if not mine:
        if resolution_nm is not None and current != resolution_nm:
            notes.append(f"pixel size differs between sections: kept your montage resolution {current} nm "
                         f"(Stitching → rendering.resolution; suggested {resolution_nm:.4g} nm)")
        return record, notes
    if resolution_nm is None:
        if name in record:
            cs.set("stitching", key, None)           # FEABAS's default: the pixel size of the coordinate files
            record.pop(name)
        return record, notes
    cs.set("stitching", key, float(resolution_nm))
    record[name] = float(resolution_nm)
    notes.append(f"pixel size differs between sections: montages will be rendered at {resolution_nm:.4g} nm "
                 f"(Stitching → rendering.resolution)")
    return record, notes


def parse_value(text: str, like):
    """Parse an edited string using the type of the current value."""
    t = text.strip()
    if isinstance(like, bool):
        return t.lower() in ("1", "true", "yes", "on")
    if like is None:
        if t.lower() in ("", "null", "none", "~"):
            return None
        return yaml.safe_load(t)
    if isinstance(like, int) and not isinstance(like, bool):
        try:
            return int(t)
        except ValueError:
            return yaml.safe_load(t)
    if isinstance(like, float):
        try:
            return float(t)
        except ValueError:
            return yaml.safe_load(t)
    if isinstance(like, (list, tuple, dict)):
        return yaml.safe_load(t)
    # a string-valued key keeps strings: 'NONE' is a real FEABAS value (e.g. the
    # rendering blend mode), so only the YAML null spellings clear such a key.
    if t.lower() in ("null", "~"):
        return None
    return t
