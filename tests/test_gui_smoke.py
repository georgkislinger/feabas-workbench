"""
Offscreen GUI smoke test: builds the main window, opens a temporary project on
the example data (if present), drives the page handlers that do not need
external environments, and fails on any error logged.

Run: python -m pytest tests/test_gui_smoke.py -q
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "Example_data_to_stitch_and_align_and_export"


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    a = QApplication.instance() or QApplication([])
    yield a


@pytest.fixture()
def window(app, tmp_path, monkeypatch):
    from feabas_workbench.core import envs
    monkeypatch.setattr(envs, "SETTINGS_FILE", tmp_path / "settings.json")
    from feabas_workbench.ui.main_window import MainWindow
    s = envs.Settings()
    s.feabas_python = ""
    w = MainWindow(s)
    errors: list[str] = []
    w.ctx.add_log_sink(lambda level, text: errors.append(text) if level == "error" else None)
    w.errors = errors
    w.show()
    app.processEvents()
    yield w
    w.close()
    app.processEvents()


def _pump(app, n=5):
    for _ in range(n):
        app.processEvents()


def test_pages_build_without_project(app, window):
    for i in range(window.page_count()):
        window.show_page(i)
        _pump(app)
    assert not window.errors


def test_project_page_scan_and_write(app, window, tmp_path):
    """The Project page on real example data when present, else on a synthetic Thermo-named dataset."""
    if EXAMPLE.is_dir():
        src, tile_w, pix, n_tiles, n_sections, first = EXAMPLE, 6144, 10.0, 400, 10, "s0035"
    else:
        from feabas_workbench.core.synthetic import make_synthetic_tiles
        facts = make_synthetic_tiles(tmp_path / "tiles", n_sections=3, rows=2, cols=2, tile=128, first_section=35)
        src, tile_w, pix, n_tiles, n_sections, first = tmp_path / "tiles", 128, None, facts["n_tiles"], 3, "s0035"
    proj = tmp_path / "proj"
    window.open_project(proj)
    _pump(app)
    page = window._pages[1]
    page.src.setText(str(src))
    page._guess()
    _pump(app)
    assert page.guesses.count() > 0
    page._use_guess()
    page._read_meta()
    assert page.tile_w.value() == tile_w
    if pix is not None:
        assert page.pix.value() == pytest.approx(pix)
        page._estimate_overlap()
        assert page.ov_x.value() > 100
    page._scan()
    # wait for the scan thread
    import time
    t0 = time.time()
    while page.plan is None and time.time() - t0 < 120:
        _pump(app)
        time.sleep(0.05)
    assert page.plan is not None and page.plan.n_tiles == n_tiles
    page._write()
    _pump(app)
    assert len(list(proj.glob("stitch/stitch_coord/*.txt"))) == n_sections
    assert not window.errors, window.errors
    # other pages react to the project
    for i in range(window.page_count()):
        window.show_page(i)
        _pump(app)
    assert not window.errors, window.errors
    # stitching test run creation
    st = window._pages[3]
    st.test_sections.set_checked({first})
    st.test_name.setText("smoke")
    st._create_test()
    _pump(app)
    assert (proj / "tests" / "smoke" / "stitch" / "stitch_coord" / f"{first}.txt").is_file()
    assert not window.errors, window.errors
    # the quality-check tab must offer the new test run as a source right away
    assert st.qc_source.findData(str(proj / "tests" / "smoke")) >= 0
    # config editor edits persist
    st.editor.set_value("matching.num_workers", 3)
    from feabas_workbench.core.configs import ConfigStore
    assert ConfigStore(proj / "configs").get("stitching", "matching.num_workers") == 3
    # pipeline clear dialog machinery on an empty step reports nothing to clear (no dialog interaction needed)
    from feabas_workbench.core.steps import STEPS_BY_KEY, clear_targets
    assert clear_targets(proj, STEPS_BY_KEY["stitch.matching"]) == []
    shutil.rmtree(proj, ignore_errors=True)


def _scan_and_wait(app, page):
    import time
    page.plan = None
    page._scan()
    t0 = time.time()
    while page.plan is None and time.time() - t0 < 60:
        _pump(app)
        time.sleep(0.02)
    assert page.plan is not None
    return page.plan


def test_project_page_keeps_each_sections_own_image_and_pixel_size(app, window, tmp_path):
    """
    Single-image overview sections differ in image size and pixel size. 'Read from image metadata' fills in the
    first tile's values; left so, every coordinate file gets its section's own. A pixel size typed in applies to all.
    """
    from test_core import _zeiss_overview_sections
    from feabas_workbench.core.configs import ConfigStore
    src = _zeiss_overview_sections(tmp_path / "raw")
    proj = tmp_path / "proj"
    window.open_project(proj)
    _pump(app)
    page = window._pages[1]
    page.src.setText(str(src))
    page.preset.setCurrentIndex(page.preset.findData("zeiss"))
    page.mode.setCurrentIndex(page.mode.findData("stage"))
    page._read_meta()
    assert (page.tile_w.value(), page.tile_h.value()) == (64, 48) and page.pix.value() == pytest.approx(20.0)
    plan = _scan_and_wait(app, page)
    assert plan.tile_size_of("s0002") == (60, 80) and plan.mixed_resolution
    page._write()
    _pump(app)
    coords = proj / "stitch" / "stitch_coord"
    assert "{TILE_SIZE}\t60\t80" in (coords / "s0002.txt").read_text(encoding="utf-8")
    assert "{RESOLUTION}\t20.3125" in (coords / "s0003.txt").read_text(encoding="utf-8")
    assert ConfigStore(proj / "configs").get("stitching", "rendering.resolution") == pytest.approx(20.0)
    # a pixel size typed in applies to every section, and the common render resolution set above is taken back
    page.pix.setValue(21.0)
    _scan_and_wait(app, page)
    page._write()
    _pump(app)
    assert "{RESOLUTION}\t21\n" in (coords / "s0003.txt").read_text(encoding="utf-8")
    assert "{TILE_SIZE}\t60\t80" in (coords / "s0002.txt").read_text(encoding="utf-8")
    assert ConfigStore(proj / "configs").get("stitching", "rendering.resolution") is None
    assert not window.errors, window.errors


def test_masks_page_shows_folds_from_a_stitched_level_where_they_are(app, window, tmp_path):
    """
    Folds detected on a stitched mip level finer than the thumbnails (padded to whole render tiles) used to be
    shown shrunk into the top-left corner of the thumbnail, off the tissue mask they belong to.
    """
    import json
    import cv2
    import numpy as np
    from test_core import _mip3_thumb_project
    st = _mip3_thumb_project(tmp_path)                       # thumbnail 100x120 at mip3, tissue everywhere
    folds = np.zeros((256, 256), np.uint8)                  # mip2 level: the section is 200x240 of it
    folds[150:152, 20:200] = 255                            # row 75, columns 10-100 on the thumbnail
    st.folds_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(st.folds_dir / "s0000.png"), folds)
    (st.folds_dir / "fold_stats.json").write_text(json.dumps({"s0000": {"mip": 2}}), encoding="utf-8")
    window.open_project(st.project.root, create=False)
    _pump(app)
    i = next(i for i, p in enumerate(window._pages) if getattr(p, "key", "") == "masks")
    window.show_page(i)
    _pump(app)
    page = window._pages[i]
    shown = {}
    page.view.set_overlay = lambda name, rgba: shown.__setitem__(name, rgba)
    page.ov_folds.setChecked(True); page.ov_tissue.setChecked(True)
    page.sections.set_current("s0000")
    page._show()
    fm = shown["folds"][..., 3] > 0
    rows, cols = np.nonzero(fm.any(axis=1))[0], np.nonzero(fm.any(axis=0))[0]
    assert fm.shape == (100, 120)
    assert 74 <= rows.min() and rows.max() <= 76                # shrunk, it sat near row 59
    assert cols.min() <= 11 and cols.max() >= 99                # shrunk, it ended near column 78
    assert not window.errors, window.errors


def test_section_picker_keeps_the_selection(app):
    """A refresh happens after every mask computation; it must not re-check every section."""
    from feabas_workbench.ui.widgets.section_picker import SectionPicker
    p = SectionPicker()
    names = [f"s{i:04d}" for i in range(5)]
    p.set_sections(names)
    assert p.checked() == names
    p.set_checked({"s0001", "s0002"})
    p.set_sections(names, {"s0001": "thumb tissue"})
    assert p.checked() == ["s0001", "s0002"]
    p.set_sections(names + ["s0005"])          # new sections are checked, old ones keep their state
    assert p.checked() == ["s0001", "s0002", "s0005"]
    p.list.item(0).setSelected(True)
    p.check_selected(True)
    assert p.checked() == ["s0000", "s0001", "s0002", "s0005"]


def test_thread_runner_calls_back_on_the_gui_thread(app):
    """The callbacks touch widgets, so they must not run in the worker thread."""
    from PySide6.QtCore import QThread, QEventLoop, QTimer
    from feabas_workbench.ui.threads import ThreadRunner

    main = QThread.currentThread()
    seen: dict = {}
    loop = QEventLoop()

    def work(progress=None, cancelled=None):
        progress(1, 1, "")
        return "ok"

    runner = ThreadRunner()
    assert runner.start(work,
                        on_progress=lambda d, t, m: seen.update(progress_main=QThread.currentThread() is main),
                        on_done=lambda res, err: (seen.update(done_main=QThread.currentThread() is main,
                                                              result=res, error=err), loop.quit()))
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    assert seen.get("progress_main") is True and seen.get("done_main") is True
    assert seen.get("result") == "ok" and seen.get("error") == ""
    assert not runner.running


def test_masks_page_shows_only_the_chosen_methods_settings(app, window, tmp_path):
    """Each tissue method has its own row; the shared rows stay."""
    window.open_project(tmp_path / "proj_masks")
    _pump(app)
    page = next(p for p in window._pages if p.key == "masks")
    window.show_page(window._pages.index(page)); page.tabs.setCurrentIndex(1); _pump(app)
    vis = lambda w: not w.isHidden()
    page.ti_method.setCurrentIndex(page.ti_method.findData("all")); _pump(app)
    assert not vis(page.ti_border_row) and not vis(page.ti_manual_row) and not vis(page.ti_texture_row) and not vis(page.ti_cleanup_row)
    page.ti_method.setCurrentIndex(page.ti_method.findData("border")); _pump(app)
    assert vis(page.ti_border_row) and vis(page.ti_cleanup_row) and not vis(page.ti_manual_row)
    assert vis(page.ti_border_black_w) and vis(page.ti_border_white_w) and not vis(page.ti_border_tol_w)
    page.ti_border_mode.setCurrentIndex(page.ti_border_mode.findData("auto")); _pump(app)
    assert vis(page.ti_border_tol_w) and not vis(page.ti_border_black_w)
    page.ti_method.setCurrentIndex(page.ti_method.findData("manual")); _pump(app)
    assert vis(page.ti_manual_row) and not vis(page.ti_cleanup_row)
    page.ti_method.setCurrentIndex(page.ti_method.findData("intensity")); _pump(app)
    assert vis(page.ti_texture_row) and vis(page.ti_invert) and not vis(page.ti_window_w)
    page.ti_left.setValue(12); page.ti_bright.setChecked(True); page.ti_bright_min.setValue(240)
    tp = page._tissue_params()
    assert tp.method == "intensity" and tp.crop_left == 12 and tp.exclude_bright and tp.bright_min == 240
    page.fold_method.setCurrentIndex(page.fold_method.findData("unet")); _pump(app)
    assert vis(page.fold_unet_row) and vis(page.fold_adv) and not vis(page.fold_dark_w)
    assert page.tabs.tabText(0).startswith("1.") and page.tabs.tabText(1).startswith("2.")
    assert not window.errors


def test_structure_tab_follows_the_setup_switch(app, window):
    page = next(p for p in window._pages if p.key == "align")
    i = page.tabs.indexOf(page._structure_tab)
    assert i >= 0 and not page.tabs.isTabVisible(i)
    assert page.tabs.tabText(0).startswith("1.") and page.tabs.tabText(1).startswith("2.")
    setup = window._pages[0]
    setup.show_struct.setChecked(True); _pump(app)
    assert page.tabs.isTabVisible(i) and window.ctx.settings.show_structure_tab
    setup.show_struct.setChecked(False); _pump(app)
    assert not page.tabs.isTabVisible(i)
    assert not window.errors


def test_denoise_card_hides_advanced_settings(app, window):
    page = next(p for p in window._pages if p.key == "preprocess")
    assert page.dn_adv.content.isHidden() and page.dn_struct_row.isHidden()
    page.dn_adv.set_expanded(True); _pump(app)
    assert not page.dn_adv.content.isHidden()
    page.dn_method.setCurrentIndex(page.dn_method.findData("structn2v")); _pump(app)
    assert not page.dn_struct_row.isHidden()


def test_log_panel_stays_put_without_autoscroll(app):
    from feabas_workbench.ui.widgets.log_panel import LogPanel
    panel = LogPanel()
    panel.resize(400, 120); panel.show(); _pump(app)
    for i in range(300):
        panel.append("info", f"line {i}")
    _pump(app)
    sb = panel.view.verticalScrollBar()
    assert sb.value() == sb.maximum()
    panel.autoscroll.setChecked(False)
    sb.setValue(10); _pump(app)
    for i in range(300, 400):
        panel.append("info", f"line {i}")
    _pump(app)
    assert sb.value() == 10
    panel.autoscroll.setChecked(True)
    panel.append("info", "last"); _pump(app)
    assert sb.value() == sb.maximum()


def test_standard_pipeline_dialog_lists_what_is_left(app, window, tmp_path):
    """Pipeline > Run the standard pipeline: queues the steps that are not done, in order."""
    from feabas_workbench.core.synthetic import make_demo_project
    from feabas_workbench.ui.dialogs import StandardPipelineDialog
    p = make_demo_project(tmp_path / "demo", n_sections=2, rows=2, cols=2, tile=128)
    window.open_project(p.root)
    _pump(app)
    dlg = StandardPipelineDialog(window.ctx, window)
    steps = dlg.steps_to_run()
    assert [s.key for s in steps] == ["stitch.matching", "stitch.optimization", "stitch.rendering", "thumbnail.downsample",
                                      "thumbnail.matching", "thumbnail.optimization", "thumbnail.render",
                                      "align.meshing", "align.matching", "align.optimization"]
    assert dlg.tree.topLevelItemCount() == 10 and "10 step(s)" in dlg.summary.text()
    dlg.render.setChecked(True)
    assert [s.key for s in dlg.steps_to_run()][-2:] == ["align.rendering", "align.downsample"]
    assert "mip 0" in dlg.mips.text()                       # the tiny synthetic sections get thumbnail mip 0
    dlg.stop_for_masks.setChecked(True)
    assert [s.key for s in dlg.steps_to_run()][-1] == "thumbnail.downsample" and "run the pipeline again" in dlg.summary.text()
    dlg.stop_for_masks.setChecked(False)
    # a finished step is skipped: fake the outputs of 'Match tiles'
    for sec in p.section_names():
        (p.root / "stitch" / "match_h5").mkdir(parents=True, exist_ok=True)
        (p.root / "stitch" / "match_h5" / f"{sec}.h5").write_bytes(b"")
    dlg.render.setChecked(False)
    assert [s.key for s in dlg.steps_to_run()][0] == "stitch.optimization"
    # a stale step keeps its outputs and is not queued either; the summary explains how to redo it
    (p.root / "configs" / "stitching_configs.yaml").write_text("matching: {num_workers: 2}\n", encoding="utf-8")
    import os, time
    for sec in p.section_names():
        os.utime(p.root / "stitch" / "match_h5" / f"{sec}.h5", (time.time() - 100, time.time() - 100))
    window.ctx.reload_configs()
    dlg._refresh()
    assert [s.key for s in dlg.steps_to_run()][0] == "stitch.optimization" and "stale" in dlg.summary.text()
    dlg.close()
    assert not window.errors, window.errors


def test_help_menu_and_about_cite_feabas(app, window, monkeypatch):
    """Help links to the FEABAS repository, the FEABAS paper and the workbench; About cites the paper."""
    from PySide6.QtWidgets import QMenu, QMessageBox
    from feabas_workbench import FEABAS_REPO, FEABAS_PAPER, WORKBENCH_REPO
    help_menu = next(m for m in window.menuBar().findChildren(QMenu) if m.title() == "&Help")
    actions = [a for a in help_menu.actions() if not a.isSeparator()]
    assert [a.text() for a in actions] == ["Workbench &manual", "Workbench on GitHub", "FEABAS on GitHub",
                                           "FEABAS paper (Wu && Lichtman, 2026)", "About"]
    opened: list[str] = []
    monkeypatch.setattr(type(window), "_open_url", staticmethod(opened.append))
    for a in actions[:4]:
        a.trigger()
    manual = window.manual_path()
    assert manual.is_file() and manual.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert opened == [manual.as_uri(), WORKBENCH_REPO, FEABAS_REPO, FEABAS_PAPER]
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "about", staticmethod(lambda parent, title, text: shown.append(text)))
    window._about()
    assert "10.64898/2026.06.07.730510" in shown[0] and "Lichtman" in shown[0] and WORKBENCH_REPO in shown[0]


def test_log_detail_levels(app, window):
    """Workbench lines always; process lines by level: errors < warnings < everything. Remembered."""
    from feabas_workbench.ui.widgets.log_panel import LogPanel, severity
    assert severity("job", "[ WARN:0@1.3] global grfmt_tiff.cpp:123 cv::TIFF_Warning ...") == "warn"
    assert severity("job", "2026-09-17 13:39:01-INFO: starting matching for s0001") == "job"
    assert severity("job", "Traceback (most recent call last):") == "error"
    assert severity("warn", "[13:00:00] thumbnail mip 0: highpass off") == "warn"
    lines = [("info", "[13:00:00] started: Match tiles\n"), ("job", "$ python stitch_main.py --mode matching\n"),
             ("job", "2026-09-17 13:39:01-INFO: starting matching for s0001\n"),
             ("job", "[ WARN:0@1.3] global grfmt_tiff.cpp:123 cv::TIFF_Warning TIFFReadDirectory: Unknown field\n"),
             ("warn", "[13:00:05] no fold masks yet\n"), ("job", "RuntimeError: failed\n"),
             ("error", "[13:00:09] failed: Match tiles\n")]
    panel = LogPanel(detail="messages")
    for level, text in lines:
        panel.append(level, text)
    shown = lambda: [ln for ln in panel.view.toPlainText().splitlines() if ln]  # noqa: E731
    assert [s[:11] for s in shown()] == ["[13:00:00] ", "[13:00:05] ", "RuntimeErro", "[13:00:09] "]
    assert not any("WARN:0" in s or "INFO: starting" in s or s.startswith("$") for s in shown())
    panel.set_detail("warnings")
    assert len(shown()) == 5 and any("WARN:0" in s for s in shown()) and not any("INFO: starting" in s for s in shown())
    panel.set_detail("full")
    assert len(shown()) == 7
    # the main window's panel writes the choice to the settings
    window.log_panel.set_detail("warnings")
    assert window.ctx.settings.log_detail == "warnings"


def test_qt_signals_keep_their_references(app):
    """PySide6 6.12.0 gave away a reference to True on every Signal.emit() (PYSIDE-3477); on Python 3.10/3.11
    the workbench aborted after a few thousand job output lines. pyproject.toml keeps that release out - if a
    later one does the same, this says so before a long run does."""
    from feabas_workbench.ui.qtcheck import guard_signal_references, lost_references
    assert lost_references() == 0
    assert guard_signal_references() == ""


@pytest.mark.skipif(sys.version_info >= (3, 12), reason="True is immortal from Python 3.12 on")
def test_a_binding_that_loses_references_is_compensated(app, monkeypatch):
    from feabas_workbench.ui import qtcheck
    monkeypatch.setattr(qtcheck, "lost_references", lambda n=200: n)
    before = sys.getrefcount(True)
    note = qtcheck.guard_signal_references()
    assert "PYSIDE-3477" in note and "compensates" in note and "PySide6<6.12" in note
    assert sys.getrefcount(True) - before > 10**9

