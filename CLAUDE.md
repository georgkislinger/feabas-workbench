# FEABAS Workbench – notes for coding agents

- Package: `feabas_workbench` (PySide6 GUI). Run: `python -m feabas_workbench [--project DIR]`. Offscreen page
  screenshots for checking layouts: `python -m feabas_workbench --project DIR --screenshot OUT` (set
  `QT_QPA_FONTDIR=C:/Windows/Fonts` on Windows so the offscreen platform has fonts).
- Layers: `core/` is Qt-free and unit-tested (`python -m pytest tests -q`); `workers/` are subprocess entry points
  (`python -m feabas_workbench.workers.<name> --spec file.json`, print `##PROGRESS {...}` / `##RESULT {...}`
  lines); `ui/` pages own one workflow window each; `vendor/feabas_3_0_5/` holds FEABAS's driver scripts, tools and
  default configs (MIT) – do not edit them.
- FEABAS steps run as subprocesses with **cwd = project folder**: FEABAS reads `configs/general_configs.yaml` from
  the cwd, so the project folder is the FEABAS working directory and the FEABAS install is never modified.
- Pipeline state is derived from files on disk (`core/steps.py`); never keep step state elsewhere. Output folders
  follow the project's configs (`rendering.out_dir`, `rendering.mip_level`, `align/ts_spec.json` for the volume):
  use the helpers there (`stitched_dir`, `aligned_dir`, `aligned_render_mip`, `tensorstore_dir`) instead of
  hard-coding `stitched_sections`/`aligned_stack`. Clearing (`clear_targets`) never deletes through a link or
  junction: test runs link the project's montages into their sandbox. Config staleness is per setting:
  `ConfigStore.save` records when each setting changed (`configs/.workbench_setting_changes.json`), each `Step`
  names the config sections that decide its results (`config_keys`/`config_exclude`), and `RESOURCE_KEYS`
  (workers, caches) never count; outside edits count as a change of the whole file.
- Coordinate files are per section: `CoordPlan.tile_size_of`/`resolution_of` (sections imaged one by one differ in
  image and pixel size; `build_plan` reads each section's own unless a size/resolution is passed, and the Project
  page passes none while its fields hold what the first tile's metadata says). Mixed pixel sizes need Stitching →
  `rendering.resolution` (`configs.apply_render_resolution`, recorded in `state.suggested` like the mip suggestions).
- A stitched mip level is padded to whole render tiles, so anything made on it is larger than the section: map it
  onto the thumbnail grid with `MaskStore.on_section_grid` (crop to `section_shape_at`, then resize), never a plain
  resize. The fold/YOLO workers take `item["extent"]` to cut the level before detection. `fold_stats.json` and
  `structures.json` are merged across runs (`workers.common.read_summary`/`write_summary`); `fold_mip(sec)` is per section.
- FEABAS 3.0.5 run-time fixes live in `vendor/winfix/sitecustomize.py`, put first on PYTHONPATH of every FEABAS job
  (`ui/bridge.feabas_env`) so they reach multiprocessing children too; keep that when adding new ways to launch
  FEABAS. (1) all platforms: `matcher.stitching_matcher` only assigns `phtm` when `compute_photometric` is true but
  returns it unconditionally, so every tile pair that passes the coarse confidence check raises `UnboundLocalError`
  and stitch matching yields no matches at all - the patch defaults that flag to true. (2) Windows: FEABAS builds
  `file://D:/...` URLs that TensorStore rejects, rewritten to `file:///D:/...`. (3) all platforms: `Stitcher` rounds a
  tile's two corners separately (halves to even), so an odd tile size at a position ending in .5 came out 1 px off and
  Optimize montage stopped with "tile size in group 0 not consistent" - the patch rounds the corner and keeps the size,
  and `set_groupings` repairs boxes of match files written before (`_true_size`: only an odd size is ever put off). New projects default to the PNG
  (`image`) render driver. The same file applies per-run settings without touching the YAML: `FW_LOCAL_RESOURCES_FILE`
  (local parallelism) and `FW_STAGE_SETTINGS` (JSON kind/field/values/cpu_budget).
- Mipmaps (`thumbnail.downsample`, `align.downsample`) default to Local parallelism "Automatic"
  (`core.local_parallel.mipmap_plan`, used by `feabas_step_spec` and `core.pipeline.run_step`): FEABAS's default
  starts a process pool per mip level per section with one job per tile of that level, which leaves a workstation
  idle, so with enough sections it runs whole sections per worker (`parallel_within_section: false`, identical
  output) and raises `cache_size` 4 -> 16 (~1/3 less CPU). Settings the project overrides are kept.
- Segmentation masks (`core/segmentation.py`, `workers/segmentation_render.py`, Export & view → Render): label images that
  match the input images are carried through the stitch tform (a `MontageRenderer` with the images' geometry, the mask
  files and clean loader settings - FEABAS adds CLAHE/inversion/brightness LUTs otherwise) and the align mesh + canvas
  offset (`render_whole_mesh`), NEAREST throughout, into `segmentation/<name>` in the aligned PNG stack's layout; mipmaps
  are 2x2 majority labels (`build_label_pyramid`), not FEABAS's mip_one_level (slow, and its nearest picks one corner).
  Image stacks are imported as one tile per section; `tools/run_demo_pipeline.py --masks` checks layout, labels and shift.
  Masks exported at a mip level k (size = image size / 2**k, rounded either way: `mask_level`) give a stack that starts
  at `first_level(k, render mip)`; they are rendered at `render_level` (up to `SUPERSAMPLE` levels finer, so
  nearest-neighbour resampling moves boundaries by a fraction of a mask pixel) and the finer levels are dropped. All
  scaling goes through `feabas.spatial.scale_coordinates` (coarse pixel = centre of its block, as FEABAS's meshes and
  mipmaps); `stack_start` (masks.json, else disk) says where a stack starts. Nearest-neighbour source coordinates are
  nudged by `NUDGE` (1/64 px): FEABAS puts a single image 1.5 px into its montage and OpenCV rounds halves to even,
  which dropped every other mask row/column of an image stack in 0.3.8 (`legacy_problem` flags such stacks); a
  single-image section's montage is an exact whole-pixel copy and the fraction goes to the align mesh
  (`_exact_montage`). `run_demo_pipeline --masks` checks that mip-k labels rendered at full resolution reproduce the
  full-resolution labels exactly, and the default rendering within half a pixel at the masks' level (grey images are
  only checked for layout at coarse levels: the labels' majority mipmaps move a grey image by ~0.25 px themselves).
- Three interpreters: the GUI's own, a FEABAS env (feabas 3.0.5 + tensorstore; numpy 2.x works) and a deep-learning env
  (torch, careamics 0.3.2 which pins torch < 2.10, ultralytics, segmentation-models-pytorch). Paths live in
  `%APPDATA%/FeabasWorkbench/settings.json`; projects may override them.
- Heavy in-process work goes through `ui/threads.ThreadRunner`; anything that needs torch/feabas goes through a
  worker in the right env via `AppContext.worker_spec` / `feabas_step_spec`.
- Test data: `Example_data_to_stitch_and_align_and_export` (Thermo Maps tiles, 10 sections, 8×5 grid, 10 nm px;
  gitignored). Without it, `core/synthetic.py` makes a synthetic dataset + project
  (`python -m feabas_workbench.core.synthetic DIR`) and `tools/run_demo_pipeline.py` runs every FEABAS step on it
  (CI does this on Linux; locally pass `--feabas-python`). Keep that green: it is the only end-to-end test. Besides the
  output counts it checks the matches themselves (`core.pipeline.match_problems`: connected montages, several coarse
  and fine match points per pair); the demo project scales FEABAS's mesh and matching grid to its small sections
  (`core.synthetic.demo_alignment_grid`), since the defaults leave one fine match point per pair. The bundled fold U-Net is `feabas_workbench/resources/fold_unet_resnet34_inference_only_fp16.ckpt`
  (smp Unet, resnet34, fp16 weights only, 49 MB; `core.masks.bundled_fold_checkpoint()`, stored in project files as
  the sentinel `"bundled"` so a project survives a move or a different install location; inside the package so wheels ship
  it). It was exported from the 280 MB Lightning checkpoint `Fold_model_ckpt/lightning_logs/version_0/checkpoints/
  best-epoch=25-val_iou=0.6638.ckpt` (gitignored, optimizer state included) and gives identical detections;
  `workers/fold_train` fine-tunes from either, since it only ever reads the weights. `_test_projects/` and `_scratch/`
  are gitignored scratch areas.
- LRZ cluster mode (per project, opt-in; part of main since 0.3.4): `core/cluster_*` is Qt-free - `cluster_transport`
  (paramiko SSH/MFA, SFTP tree copies, the Miniforge environment script), `cluster_storage` (dssusrinfo parsing, home
  vs DSS containers, the ~5x-raw storage estimate), `cluster_workspace` (profile in `.workbench-cluster/workspace.json`,
  request bundles, the separate `view` project that shows remote results), `cluster_remote`/`cluster_runner` (run only
  inside Slurm on the compute node, never on a login node). `ui/cluster_backend` sits behind `ctx.jobs.submit`, so the
  normal Run buttons dispatch remotely while `ctx.cluster_enabled`; `ui/cluster_setup` is the setup window. Images
  travel over SSH (default) or Globus; passwords, MFA codes and tokens are never stored.
  Things that are easy to get wrong there: (1) FEABAS takes only `general_configs.yaml` and the `default_*` files from
  the folder it runs in and reads the stage configs from `working_directory/configs`, so the per-command configs
  `cluster_remote.execute` writes are a record, not what FEABAS reads - a run's worker count and stage settings go
  through the run-time hook (`FW_NUM_WORKERS`, `FW_STAGE_SETTINGS`, and `FW_LOCAL_RESOURCES_FILE` to name the one
  section of a fanned-out thumbnail task). (2) Every request's job is named `feabas-<run id>`; a refused `sbatch`
  leaves `sbatch-failed` (SubmissionRejected, the step fails), an unconfirmed one is found again by `recover()`
  (receipt, log, queue, accounting) - never leave a journal entry that nothing can settle. (3) The view is a copy:
  `cluster_workspace.refresh_view` brings in the PC's newer coordinates and section order on 'use cluster' and before
  each request; masks belong to one side's thumbnails and only move on request. (4) What a changed setting archives
  at LRZ (`changed_steps`) and what the view marks stale (`remote_scan`) both come from `steps.steps_decided_by`.
  The remote side can be run on one machine: build a bundle (`build_workspace_bundle`), copy it and the tiles to the
  folders its manifest names and run its `job.sh` with `SLURM_JOB_ID` set.
- PySide6 6.12.0 gives away a reference to `True` per `Signal.emit()` (PYSIDE-3477): on Python < 3.12 the GUI aborts
  after a few thousand signals. `pyproject.toml` keeps it out there; `ui/qtcheck.py` measures at start and pads the
  reference counts of an installation that has it; a test fails on any binding that loses references.
- Workers in other interpreters get `core/jobs.worker_env()` on PYTHONPATH, a staged copy of the package under
  `%APPDATA%/FeabasWorkbench/worker_pkg/<version hash>` holding only `core/`, `workers/`, `vendor/` (one folder per
  version of those files, so a running worker's files are never replaced). Never put `package_root()`
  itself there: for a wheel install that is site-packages (for a frozen build the bundle), and its compiled numpy/cv2
  would shadow the other interpreter's own. Release: bump `pyproject.toml`, `__init__.py`, `CITATION.cff`, README
  "How to cite", CHANGELOG; `python -m build` → `pip install dist/*.whl` in a clean venv; push tag `vX.Y.Z` → GitHub
  Release + PyPI (trusted publishing from `.github/workflows/release.yml`, environment `pypi`, no token).
