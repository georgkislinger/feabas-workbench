# Changelog

All notable changes to FEABAS Workbench. The format follows [Keep a Changelog](https://keepachangelog.com/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- **A FEABAS step that runs out of memory says so, and that fewer workers fix it.** Render montages on an
  image stack of large TIFFs filled the log with OpenCV's `can't read data: unknown exception` and `No space
  for strip buffer` and FEABAS's `Image file … not valid!`, section after section. It read like damaged files;
  in fact each of the step's workers (up to 15 by default) was decoding the section's whole image at the
  same time and the PC had no memory left. (OpenCV 5.0.0 decodes an 8-bit TIFF strip through a buffer of four bytes per
  pixel, so a file written as one strip - as ImageJ/Fiji writes them - takes about six times its size to
  read: 873 MB for a 12000 × 12000 px image of 137 MB.) With fewer workers the same render went through.
  - The workbench now puts a line under the first such message, again at most once a minute while they keep
    coming, and at the end of the job's output (where the *Job failed* dialog shows it too): the step ran out
    of memory; an image called 'not valid' for that reason is fine; use fewer workers - halve the step's
    *workers* setting, down to 1 if need be - and run it again, what is finished is not redone; Task Manager
    need not show the memory as full, because a request that was refused was never used.
  - Measured for a stack of 12000 × 8000 px 8-bit images: about 2 GB per render worker (2.2 GB with 1 worker,
    4.2 GB with 2, 5.9 GB with 3, 8.0 GB with 4, 10.5 GB with 6; Linux, peak of the process tree). FEABAS starts at most one render worker per output tile,
    and such an image is 6 tiles of 4096 px, so 6, 12 and 15 workers are the same six processes - lowering
    15 to 12 changes nothing. The troubleshooting table of the user guide says so.
  - It recognises the out-of-memory messages of OpenCV, NumPy, Python, Windows and Linux in any FEABAS step,
    in the GUI and in `core.pipeline.run_step` (`tools/run_demo_pipeline.py`). Deep-learning steps are left
    out: their remedy is a smaller batch or tile, not fewer workers.
  - How the steps run is unchanged: no worker count is lowered for you.

### Validation
- The lines of the run that prompted this (OpenCV 5.0.0 on Windows) are a test: the note follows the first of
  them once, the summary closes the output, an unreadable or missing file gets neither.
- Reading a 12000 × 12000 px single-strip TIFF with OpenCV 5.0.0 under a memory limit (Linux) gives the same
  two messages at the same source lines (`loadsave.cpp:616` "unknown exception"; `grfmt_tiff.cpp:933` after
  "No space for strip buffer"), and FEABAS 3.0.5's render of a 9000 × 9000 px single-strip stack under a
  limit prints the latter with the note under the first of them.

## [0.3.10] – 2026-11-13

### Fixed
- **The workbench could end abruptly in the middle of a run** ("Fatal Python error: bool_dealloc") on Python
  3.10 and 3.11 with PySide6 6.12.0, released the day after 0.3.9. That release gives away one reference to
  `True` on every `Signal.emit()` (PYSIDE-3477). The main window has about 3,700 of them to lose and uses one
  per job output line and per progress update (every 1.5 s): roughly 90 minutes of a running job. Python 3.12
  and newer are not affected (`True` is immortal there), nor is the Windows executable (built with 3.12).
  `tools/install.bat` creates a Python 3.11 environment, so installations made since 8 October can have it.
  - New installations and updates get PySide6 below 6.12 on Python 3.10/3.11 (`pyproject.toml`).
  - An installation that already has it is recognised at start: the workbench compensates for the lost
    references in that session and the log says how to install another PySide6 (`tools\install.bat` again, or
    `python -m pip install "PySide6<6.12"`).
  - `--selfcheck` reports the PySide6 version and fails on a binding that loses references.

- **Cluster mode: a job that Slurm refused locked the project.** When `sbatch` said no (wrong QOS, too much
  memory, no access to the partition), the request stayed "submitting" for good: Refresh failed each time,
  Cancel did nothing, every Run button answered "Wait for the current cluster job" and the cluster settings
  that could correct the request could not be saved. The message named a "Recover job ID" button that never
  existed.
  - A refusal is now what it is: the step fails at once with Slurm's own message, nothing is waited for, and
    the settings can be changed.
  - A submission whose outcome is unknown (connection lost, `sbatch` timed out) is settled by Workbench
    itself at the next refresh. Each request's job has its own name (`feabas-<8 characters>`), so it is
    found by its receipt, its log file, the queue or the accounting; if Slurm knows no such job after two
    minutes, the request failed and can be run again. No second job is ever submitted for one request.
  - **Cluster settings → Advanced → Stop waiting for a job…** is a way out for a job whose state can no
    longer be settled. Nothing is cancelled at LRZ.
  - Cancelling a job that has already ended is no longer an error.
- **Cluster mode: *Make thumbnails* failed at random with more than one simultaneous section.** Each section
  ran as its own FEABAS process and was addressed by its position. FEABAS makes thumbnails in phases that
  each list the sections which have reached them, so a section that overtook an earlier one found nothing at
  its position: no thumbnail, no mask, and the job ended with "missing outputs". Every process is now given
  its section's name, as local parallelism does. (The demo project hid this: its thumbnails are made from
  full resolution, which every section has from the start.)
- **Cluster mode: coordinates written on the PC were not the ones sent to LRZ.** Cluster mode works on a
  copy of the project's inputs that was made once, when cluster mode was first used. Coordinates or a section
  order written on the PC afterwards never reached it, and the old ones were sent without a word.
  - When cluster mode is switched on, and before each request, the copy takes over coordinate files (with
    the source, volume and preprocessing settings that describe them) and `section_order.txt` if the PC's
    are newer. The log says so, and that LRZ will start again from tile matching. Coordinates written in
    cluster mode are newer and stay.
  - Masks, detections and manual matches are images and points at thumbnail size, so they belong to the
    thumbnails of the side they were made on and are not sent on their own. The log counts the PC's that
    are newer or missing, and **Cluster settings → Advanced → Copy this PC's masks into the cluster copy…**
    carries them over on request.
  - Whatever the copy loses is kept in `.workbench-cluster/replaced/<time>`.
- **Cluster mode: one changed setting archived far more than it affects.** Any change in a settings file
  moved everything from that file's first step on into the archive at LRZ: another resampling method for
  the aligned stack, or fewer mipmap levels, also archived the meshes, the fine matches and the optimization
  (and the next *Render* failed with "needs Optimize stack"); another tile size for the rendered montages
  archived the tile matching too. A request now archives the steps its changed settings decide, and what
  comes after them - the rule a local project uses for stale steps. The cluster view marks the same steps
  stale. A new section order starts again from coarse matching, not from the thumbnails.
- ***Optimize montage* stopped with "tile size in group 0 not consistent"** for sections whose tiles have
  an odd height and a stage position ending in .5. FEABAS rounds a tile's two corners separately, halves to
  the even number, so such a tile came out 1 px taller or shorter than the others (4095, 4096, 4094 for
  three tiles of 4095 px), and FEABAS requires the tiles of a section to be one size. Odd widths had the
  same fault without the message (FEABAS's width check tests the heights again). The run-time patch now
  rounds the corner and keeps the size. Match files written before are repaired when *Optimize montage*
  loads them, so the sections that failed only need that step run again - no new matching - and the log
  says when tile sizes were set this way. Tiles that really differ in size are refused as before.
- **Cluster mode: every step ran with the "workers per section" count**, also the steps that work on the
  whole stack and should use the whole allocation (fine matching with 16 of 32 cores in the CPU preset; with
  one worker per section, one process). The cluster runner wrote each step's settings into a folder of its
  own, but FEABAS reads the stage configs from the working directory and only the general settings from
  the folder it runs in, so that copy was never read. A step's worker count now reaches FEABAS through the
  run-time hook (`FW_NUM_WORKERS`).
- **Cluster mode: the mipmap steps** (*Make thumbnails* with one section at a time, *Mipmaps for PNG stack*)
  decide as *Automatic* does on the PC, within the job's cores and memory: whole sections per worker and a
  16-tile read cache, unless the project sets these itself. For 8 sections on 4 cores: 97 s instead of 357 s
  (100 s on the PC).
- **Cluster mode: previews.** Once a job's previews no longer fit the small package (64 MB, 16 MB per
  file), every finished job downloaded all of them again into a folder of its own that was never removed.
  They now go into one folder that is kept: files that did not change are not fetched again, and the
  folders of earlier jobs are removed.
- **Cluster mode: *Free this project's LRZ storage…*** measured the project with a limit of 90 seconds, too
  short for the millions of files of a large project on a DSS container - the very projects it is for. It
  now has an hour, and the deletion four.
- Cluster mode: a job that ended in the moment between reading its status and asking Slurm was recorded as
  failed although it had completed; a transfer that Globus paused (expired sign-in, endpoint offline) was
  never looked at again; and the first synchronization uploaded this PC's test runs with the project.
- Cluster guide and README no longer describe cluster mode as a local build of 0.3.3.

### Validation
- Reproduced on Linux with Python 3.11.18: 6.12.0 loses exactly one reference per emission, 6.11.2 and 6.11.3
  none; the real main window aborted in `core/jobs.py` after 3,700 lines of a 5,000-line job, and runs 6,000
  lines and exits cleanly with the compensation. Other projects report the bug for the Linux build of PySide6;
  Windows was not tested.
- Cluster code run end to end on one machine, as a job script under a stand-in for Slurm: all 12 steps of
  the pipeline on 8 sections with 4 at once. With thumbnails at mip 3, *Make thumbnails* left 2 of 8
  thumbnails missing and the job failed; with the fix, three runs from scratch gave 8 of 8 each. After all
  changes the whole pipeline completes again, in 295 s of step time against 667 s before on the same 4
  cores (*Mipmaps for PNG stack* 106 s against 361 s).
- The login-node commands for submitting and finding a job run in tests against stand-ins for `sbatch`,
  `squeue` and `sacct`: accepted, refused, timed out, found in the queue, in the accounting, by its log.
- Tile sizes, against FEABAS 3.0.5 itself: four tiles of 4095 × 6145 px at positions ending in .5 give four
  different sizes and FEABAS's refusal; with the patch one size from the coordinate file and from a match
  file written before, the same boxes as FEABAS for an even size, and still a refusal for tiles of
  100 and 90 px. The demo pipeline passes with 384 and 387 px tiles. (At 385 px it does not, with or without
  the patch: the synthetic tiles there lie 1 px off their coordinates and one tiny montage loses its
  matches.)
- A test emits 200 signals and fails if any reference is lost, so a later PySide6 with the same fault shows up
  in CI (which had passed for 0.3.9 one day before 6.12.0 appeared).

## [0.3.9] – 2026-10-07

### Added – segmentation masks exported at a mip level
- **Segmentation masks (labels)** now also takes masks exported at a lower resolution, for example a
  large volume's segmentation saved at mip 3 (an eighth of the width and height). The level is read
  from the sizes (any level up to 12, rounded up or down as mip exports are), and all masks must be at
  one level. Each mask pixel stands for the block of image pixels it covers, the convention of FEABAS's
  mipmaps and of majority or average pyramids.
  - **Output:** the aligned stack starts at the masks' level, or at the images' render level if that is
    coarser, with no finer levels. The status line says *from mip N*, the overlay enlarges the masks
    when you zoom in, and exports start at that level (VAST and OME-Zarr level 0, images per section at
    that mip or coarser).
  - **Rendering:** two levels finer than the masks, then reduced by majority to their level. Rendering
    right at the masks' level moved label boundaries by up to half a mask pixel per resampling, by the
    same amount across a section, so the sections jittered against each other (up to 0.9 px at mip 2 in
    the test project). Masks at mip 3 are rendered from a quarter of the full-resolution pixels, at mip 4
    from a sixteenth.
  - **Safety:** masks are never mixed into a stack that starts at another level (Clear first). A render
    interrupted at another level is redone, not reused.
- User guide: *Masks exported at a mip level*, and *Getting aligned masks into VAST*. VAST keeps a
  segmentation layer in a single `.vss`/`.vsseg` file, so export one image per section and use VAST's
  *Import Segmentation from Images*.

### Fixed
- Aligned masks of an image stack (one image per section) lost every other row and column of the masks.
  FEABAS places a single image 1.5 px into its montage, so every nearest-neighbour sample fell exactly
  between two mask pixels, and OpenCV rounds halves to even: rows and columns 0, 2, 2, 4, 4, …, so a
  1-px-wide label could vanish. Such a mask is now copied into the montage in whole pixels, and the
  remaining fraction of a pixel goes into the alignment step, so each mask is resampled once, from the
  exact mapping. Other samples are nudged by 1/64 px so exact halves all round the same way.
- Aligned masks in a project whose aligned images are rendered at mip > 0 (`rendering.mip_level`) came
  out at full resolution, filed under the images' level with that level's resolution. FEABAS's
  `render_whole_mesh` renders at its loader's resolution, which was the full-resolution montage. They
  now start at the images' level: rendered at full resolution, reduced by majority, finer level dropped.
- Mask stacks rendered by 0.3.8 are marked stale with the reason. Clear them and render them again;
  Render refuses to resume them.

### Packaging
- Public version 0.3.9 for the Windows executable, wheel, source archive and PyPI package.

### Validation
- Coordinate-coded masks (each pixel holding its column or row number) show what the montage step does:
  0.3.8 mapped columns 0, 2, 2, 4, 4, … of an image stack; now every column and row is used exactly
  once, and masks at mip 3 come out as exact 8 × 8 (mip 0) or 4 × 4 (mip 1) blocks, on the same pixel
  grid as the full-resolution masks.
- Against FEABAS's own aligned images of an image stack rendered at mip 1, masks made from the images
  land within 0.14 px (full-resolution masks) and 0.22 px (masks at mip 1), on average 0.06 and 0.09 px.
- `tools/run_demo_pipeline.py --masks` also carries the input images and 16-bit labels exported at
  `--mask-mip`; both stacks must start at the right level with the images' tile layout. The labels,
  rendered at full resolution, must reproduce the full-resolution labels' own mipmap (≥ 99.9 %
  identical, no shift); rendered as by default, within half a pixel of their level. Grey images are no
  measure of position at coarse levels: the labels' majority mipmaps move a grey image by themselves
  (~0.25 px at mip 3 against averaging, ties going to the darker value). `--render-mip` renders the
  aligned images at a coarser level. CI runs the 2×2-tile demo with masks at mip 2 (identical either
  way) and an image stack rendered at mip 1 with masks at mip 3 (identical at full resolution; by
  default 93–95 % of labelled pixels agree, shift up to 0.25 px at mip 3).

## [0.3.8] – 2026-10-05

### Added – segmentation masks follow the alignment
- For masks drawn on an image stack whose alignment you improve: import the stack as one image per
  section, align it, and **Segmentation masks (labels)** (Export & view → Render) renders the masks
  through exactly the transforms the images went through. Each mask is placed with its section's
  stitching transform and moved by its alignment mesh onto the aligned stack's canvas, with
  nearest-neighbour sampling throughout and none of the images' intensity processing. Every output
  value is one of the input labels.
  - **Input:** 8- and 16-bit greyscale PNG or TIFF, one per input image, matched by file name or in
    section order. Masks that don't fit (size, bit depth, count, format) are refused with the reason
    before anything is rendered.
  - **Output:** the aligned PNG stack's layout (same tiles, names and section folders at every mip
    level), with mipmaps that keep each 2×2 block's majority label.
  - **Export and checking:** export it like the images (VAST tiles, OME-Zarr, or the new one image per
    section), and check it as a colour overlay under View aligned sections. The status line says when
    the alignment or the mask files changed after rendering.
- Export: *one image per section* writes whole sections at a chosen mip level (PNG or TIFF, 8- or 16-bit)
  for tools that import image sequences; the export tab can export an aligned mask stack as well as the
  images.

### Fixed
- The VAST export always wrote `SourceBytesPerPixel: 1`; a 16-bit stack now gets 2.
- The end-to-end check reported "0 matched tile pairs" for every section of an image stack (one image
  per section), which has no tile pairs to match. FEABAS itself handles such sections fine.

### Packaging
- Public version 0.3.8 for the Windows executable, wheel, source archive and PyPI package.

### Validation
- With FEABAS 3.0.5, masks made from the input images themselves line up with the aligned images.
  The tile layout is identical at every mip level, and the remaining offsets are within the
  nearest-neighbour ±0.5 px: ≤ 0.31 px for one image per section, ≤ 0.7 px (in y) with overlapping
  tiles, ≤ 0.14 px at mip 2 thanks to the majority mipmaps.
- 16-bit labels come out exactly; no new values at any level.
- CI carries both 8-bit images and 16-bit labels through the alignment and checks them, for 2×2 tiles
  per section and for an image stack with masks matched in order.
- The Windows and Linux test matrix (Python 3.10–3.14) and both FEABAS end-to-end runs passed; the
  release wheel was installed and started in a clean environment.

## [0.3.7] – 2026-10-02

### Changed – mipmaps use the whole PC
- *Make thumbnails* and *Mipmaps for PNG stack* left a workstation mostly idle (~1% CPU on 64
  threads, one section a minute). FEABAS's own way mipmaps one section at a time, and within it every
  mip level is a new pool of worker processes with only as many jobs as the level has tiles (25, 9,
  4, 4, … for 64 tiles; ~40 short-lived processes per section). Their new Local parallelism default,
  **Automatic**, hands whole sections to the workers when there are enough sections (FEABAS's own
  `parallel_within_section: false`), one per core of the CPU budget as far as RAM allows. It also
  raises the tile read cache from 4 to 16 tiles, which stops the re-reading of each source tile. The
  output is the same file for file. On 4 cores and four 64-tile sections the step took 170 s instead
  of 325 s; a 32-core PC gains far more. Settings chosen under *downsample* are kept, the log says
  what each run used, and *Existing FEABAS settings* runs FEABAS exactly as configured. The values
  reach FEABAS through the job environment only; the project's YAML is not touched.

### Fixed
- *Cancel* could leave a half-written PNG/JPEG tile in a montage, the aligned stack or a mipmap
  level, and FEABAS keeps every tile file that exists when it renders a level again. Tiles cut short
  by the kill are now removed with the other incomplete outputs, so the next run makes them again.

### Packaging
- Public version 0.3.7 for the Windows executable, wheel, source archive and PyPI package.

### Validation
- The Windows and Linux test matrix (Python 3.10–3.14) and the FEABAS end-to-end pipeline passed, the
  pipeline now with both mipmap steps on Automatic; the parallelism tests passed against the FEABAS
  runtime. With FEABAS 3.0.5, four sections of 64 PNG tiles gave byte-identical mipmaps on every path
  (FEABAS's default, sections side by side, with and without the larger cache). The release wheel was
  installed and started in a clean environment.

## [0.3.6] – 2026-09-28

### Fixed
- Local parallelism never used hyper-threads: the CPU budget was capped at the physical cores even
  when a larger total CPU budget was set, so on a 32-core / 64-thread PC "4 sections × 12 workers"
  ran 2 sections at once. Without a set budget the physical cores remain the default (FEABAS's
  own); a budget you set may now go up to the logical CPUs. The plan says which limit reduced
  the sections at once (CPU budget, RAM or section count) and what would lift it, and the dialog
  shows physical cores and logical CPUs.
- Steps went *stale* right after running. Staleness compared whole config files, and the coarse
  alignment's settings share the thumbnail config: saving any of them (even the worker count) made
  *Make thumbnails* stale, and since 0.3.5 that passed on to the masks, *Match thumbnails* and
  *Optimize coarse stack*, although those had just been run with the new settings. The workbench
  now records which setting changed when; each step reacts only to the settings that decide its
  results, worker counts and cache sizes never count, and the reason names the changed settings.
  Files edited outside the workbench still count as a change for every step that reads them;
  changes made before 0.3.6 are not held against existing outputs. Cluster mode ignores the same
  run-only settings when it compares configurations.

### Packaging
- Public version 0.3.6 for the Windows executable, wheel, source archive and PyPI package.

### Validation
- The Windows and Linux test matrix (Python 3.10–3.14) passed, with regression tests for the
  32-core / 64-thread case and for settings changes after *Make thumbnails*; the parallelism tests passed against the FEABAS runtime; the release
  wheel was installed and started in a clean environment.

## [0.3.5] – 2026-09-28

### Fixed – what "done", "stale" and "Clear" mean
- *Clear…* on a test run's step card cleared the **project's** outputs instead of the test run's.
  It now clears the test run's own folder, and clearing never deletes through a link or junction
  (alignment test runs link the project's rendered montages; the dialog lists what it left alone).
- Clearing *Mipmaps for PNG stack* deleted the whole aligned stack including the full-resolution
  render, and clearing *Mipmaps for volume* deleted the whole volume. Both now remove only the
  downsampled levels (the volume's `info` and `align/ts_spec.json` are cut back to match).
- Output folders set in the configs (`rendering.out_dir` for montages and the aligned stack,
  `tensorstore_rendering.out_dir`) were ignored: those steps never showed as done, and *Clear*
  removed nothing, so FEABAS skipped the old outputs on the next run. Steps now look where FEABAS
  writes (relative paths are relative to the project), at the configured render mip, and clear only
  FEABAS's own folders in a folder you chose.
- *Mipmaps for volume* showed *done* as soon as the volume render started, and *Mipmaps for PNG
  stack* as soon as the first section had one level. They now count the finished mip levels
  (`align/ts_spec.json`) and the sections whose coarsest level is written.
- Pressing *Apply* with nothing changed rewrote the config file and made every output of that stage
  *stale*. Config files are now written only when their content changes; an override file whose
  last key is reset stays as `{}` (FEABAS fails on an empty one).
- Staleness is judged section by section (pair by pair for matches): running an earlier step for a
  few more sections no longer marks the finished ones stale, and a section whose inputs changed is
  no longer missed. Staleness is passed on downstream, rewritten coordinate files make *Match tiles*
  stale, and a new coarse solution makes the meshes stale (FEABAS starts them from it).
- *Run* on a stale step did nothing (FEABAS skips outputs that exist). It now offers *Clear, then
  run* or *Run without clearing*.
- Restoring a snapshot rewrote every file, which hid what it changed. Only differing files are
  written now, so outputs computed later from other inputs show as stale; snapshot paths are checked
  against the list of snapshotted folders.

### Fixed – projects, settings and test runs
- A copied, moved or renamed project (and any test run in it) still pointed FEABAS's
  `working_directory` at the original folder, so FEABAS read and wrote the original project. The
  path is repaired when a project is opened and before every FEABAS step or tool.
- A corrected pixel size had no effect: FEABAS caches the first run's resolution in
  `configs/resolutions.yaml`. The cache is removed when new coordinate files carry another value
  (in cluster mode too).
- Writing the coordinate files overwrote thumbnail and working mip levels chosen on the Masks and
  Alignment pages, and every thumbnail mip change also rewrote `meshing.mask_mip_level`, so FEABAS
  read existing high-resolution masks at the wrong scale. Suggested mips now replace only values the
  workbench set itself; the mask mip belongs to `align/material_masks` alone.
- The compute settings on the Setup page (CPU budget, parallel framework, log level) were not
  written by *Apply*.
- Creating a montage test run wrote the quick settings into the project's configs (making project
  outputs stale); they now go into the test run's copy only. Test runs no longer inherit the
  project's configured output folders, and alignment test runs link the montages from wherever the
  project renders them.
- *Open project* turned any folder into a project without asking, and a missing last or recent
  project was silently recreated empty (e.g. a disconnected drive). Both now ask or refuse; *New
  project* warns about a non-empty folder.
- Duplicate names in `section_order.txt` listed a section twice.

### Fixed – masks
- *Split section* painted the line as *exclude* (255), leaving a blank strip in the output; it now
  uses FEABAS's split material (200) as documented.
- Masks made for earlier thumbnails (thumbnails made again at another mip) crashed composing or were
  resized silently: the footprint backup is rebuilt, a tissue mask older than its thumbnail is
  computed again (imported ones resampled), and stale fold masks are left out after asking.
  *Clear…* on *Make thumbnails* removes the masks drawn on them.
- Composing read widget values from the worker thread; hole filling and border bands are
  vectorized (they looped over every connected component); mask temp files no longer look like
  masks to the section listing.

### Fixed – tiles, jobs and robustness
- TIFFs with a print resolution (72 or 300 dpi) were read as pixel sizes of hundreds of
  micrometres; whole-number dpi values are ignored, ImageJ units are honoured and implausible sizes
  rejected.
- A project folder inside the tile folder made tile scans count its preprocessed copies as more raw
  tiles.
- Switching between raw and preprocessed tiles ignored coordinate files written with absolute paths,
  and switched to incomplete or missing folders without a word.
- A cancelled FEABAS step could leave a truncated `.h5` that FEABAS then skipped as finished;
  unreadable outputs written by the cancelled run are removed. Histogram matching and denoising
  write each tile under a temporary name first.
- Two jobs queued in the same second shared one spec file.
- The staged worker package was replaced in place, under workers still importing it (a second
  installation or version); each version now gets its own folder. `settings.json` is written
  atomically.
- The FEABAS run-time patch on `PYTHONPATH` shadowed an environment's own `sitecustomize`; it now
  runs it too.
- Closing the window while a background task was just finishing could crash the application:
  stopping a task released its worker before the worker's thread had ended.

### Fixed – setup and export
- RTX 50-series (Blackwell) GPUs were given CUDA 12.6 PyTorch builds, which cannot run on them;
  *auto* now reads the compute capability and picks the CUDA 12.8 build (driver ≥ 570), which is
  also selectable.
- Installs forced `--index-url https://pypi.org/simple`, overriding pip mirrors and proxies (also in
  `tools/install.sh` / `install.bat`); only PyTorch keeps its dedicated index.
- *Download micromamba* and *Check selected* froze the window; both run in the background. The
  download takes the official release binary and checks it against its published SHA-256.
- A failed environment install is reported; the install handler is connected once.
- Export and the aligned-stack viewer assumed the stack was rendered at mip 0: a stack rendered at
  a coarser `rendering.mip_level` now exports with that level as full resolution (voxel size scaled).
- Structure detection progress assumed a `structures.json` existed; structure sources and the
  quality-check viewer use the configured montage folder.

### Tests, CI and packaging
- `tests/test_safety.py`: 42 regression tests for the fixes above, core and offscreen GUI.
- The end-to-end run now checks the matches themselves (every montage connected, several coarse and
  fine match points per pair). FEABAS's default mesh and matching grids left one fine match point
  per section pair on the synthetic sections, so the demo project scales them to its section size.
- CI also tests Python 3.10, the oldest version `pyproject.toml` accepts.
- `THIRD_PARTY_NOTICES.md` covers what the Windows build carries (Qt/PySide6 under LGPL-3.0,
  paramiko under LGPL-2.1, and the rest); the build includes the GNU license texts (`LICENSES/`)
  and each package's license files, and keeps paramiko as replaceable source files.

### Packaging
- Public version 0.3.5 for the Windows executable, wheel, source archive and PyPI package.

### Validation
- The Windows and Linux test matrix (Python 3.10–3.14) passed: 208 tests on Linux, 3 skipped
  there (a Windows-only test and the two that need the separate FEABAS runtime, which run in the
  end-to-end job).
- The synthetic FEABAS pipeline passed run directly and through the GUI's job queue, now with the
  match checks (14–17 fine match points per section pair); the frozen Windows application passed
  its self-check and rendered every page; the release wheel was installed and started in a clean
  environment.
- Full FEABAS image processing at LRZ remains unvalidated.

## [0.3.4] – 2026-09-25

### Added
- Bring the cluster-mode development builds into the public release: guided LRZ setup,
  SSH or Globus data transfer, persistent remote job monitoring, previews and export downloads
  through the usual workbench controls. See the cluster.1–cluster.6 entries for details.
- Local section/worker parallelism with CPU and RAM planning; pixel-based N2V training
  selection; live training/validation loss and best-patch previews with graceful stopping.

### Fixed
- Run the FEABAS-dependent parallelism tests in the dedicated runtime CI job; GUI-only
  installations skip those two integration checks because FEABAS lives in a separate environment.

### Packaging
- Use public version 0.3.4 for the Windows executable, wheel, source archive and PyPI package.
- Full FEABAS image processing at LRZ remains unvalidated; live training previews and graceful
  N2V stopping currently apply to local execution.

## [0.3.3+cluster.6] – 2026-09-24 (development build)

### Added
- Local parallelism controls for tile matching, montage optimization/rendering, stitched
  mipmaps/thumbnails, aligned PNG section rendering and aligned PNG mipmaps. Choose workers
  within sections, across sections, or both; CPU/RAM estimates limit simultaneous sections.
  Project settings and section logs remain separate from cluster resource settings.
- N2V training selection based on usable pixels instead of a minimum number of files, with
  pixel-based auto-selection. A sufficiently large single image is accepted; training and
  validation use non-overlapping spatial regions with recorded patch locations.
- Live training and validation loss curves and a fixed held-out original/best-denoised patch
  comparison for local N2V-family training. Stop after the current epoch while retaining the
  checkpoint with the lowest validation loss.

### Fixed
- Clearing the denoising training selection now persists; model selection prefers the saved
  best checkpoint. Existing training runs are protected by requiring a new run name.
- Parallel thumbnail phases stay on the same named section when other mipmaps are incomplete.
  Aligned rendering initializes the shared canvas once before processing sections in parallel.
- A failed parallel section stops sibling and pending work and reports the original failure.
- Disable CAREamics' console progress bar at construction so epoch progress messages remain
  readable by the GUI. Large training images are sampled one at a time with bounded patch arrays.

### Validation
- 168 regression tests passed; one Linux-only test skipped on Windows.
- A complete synthetic parallel pipeline, including a partial-section thumbnail run, passed.
- Short CPU N2V and N2V2 runs verified both loss curves, best-model previews, graceful stopping,
  checkpoint reload and prediction. RAM planning remains approximate; live denoising feedback
  and graceful stopping are currently local-mode features.

## [0.3.3+cluster.5] – 2026-09-23 (local build)

### Added
- The home folder is offered as project storage next to assigned DSS containers; its quota
  is read from `dssusrinfo`. Setup estimates the project's storage need (about 5× the raw
  images, plus one copy per preprocessing variant and the FEABAS environment) and warns
  before a folder that is too small is used.
- Images, job inputs, previews, exports and rendered stacks can travel directly over SSH:
  resumable, size-checked, never deleting at either end, no Globus Connect Personal needed.
  Default for home-folder projects and datasets below ~200 GB; Globus stays available.
- **Leave cluster mode** in the top bar, the Pipeline menu and the setup window. Submitted
  jobs keep running at LRZ; monitoring pauses until cluster mode is chosen again.
- The Sync button becomes **Stop transfer** while an SSH copy runs.
- **Optional: prepare deep-learning tools at LRZ**: the counterpart of the local deep-learning
  environment (CPU PyTorch, segmentation-models-pytorch, ultralytics, careamics), used by fold
  detection, YOLO and Noise2Void at LRZ.
- **Free this project's LRZ storage…**: shows the folder's size and which exports are on this PC,
  then deletes only the folder the storage step created (optionally the environments too).
- The setup window's log keeps a history and streams environment installs line by line; it
  shares a draggable splitter with the tabs.

### Fixed
- **Prepare FEABAS at LRZ** creates a Miniforge Python 3.11 environment (LRZ's python modules
  stop at 3.8, its default python3 is 3.6) with headless OpenCV for compute nodes.
- Leaving cluster mode no longer refuses while a job or Globus transfer is active, including
  a transfer left unconfirmed; only an operation in progress has to finish.
- Jobs failed at once on CoolMUC-4 with "module: command not found": batch shells do not
  define `module`. job.sh no longer loads modules unless some are chosen under Advanced, and then
  initialises the module system itself.
- The setup window fits the screen it opens on and its tabs scroll; on a 1280x800 display at
  200 % its bottom buttons were off-screen and it could not be made smaller.
- Closing the LRZ sign-in dialog, declining the host key or stopping a copy is a status line,
  not a failure; error dialogs show the message, the traceback goes to the log only.
- After signing in, the first storage entry is selected; before, the list stayed unselected
  and "Use this storage folder" received an empty path.
- "Sync project & images" and "Save cluster settings & use cluster" showed an underlined
  letter instead of "&".
- Bulk preview downloads compared local files with the new remote manifest instead of the
  previous one, so previews updated by a later run were kept as if they were local edits.

### Removed
- The cluster.1 "Run on cluster" window (`ui/cluster_dialog.py`), unreachable since cluster.2
  replaced it with the setup window and per-project cluster mode.

## [0.3.3+cluster.4] – 2026-09-22 (local build)

### Fixed
- Query supported SSH authentication methods after verifying the host, before
  asking for credentials. Interactive password/MFA login no longer asks for an
  unused extra password before the server's own challenges.

### Validation
- Added a real local SSH server test for interactive-only password/MFA; password
  plus MFA, encrypted-key plus MFA, and changed-host-key rejection still pass.
- 134 regression tests passed. Live LRZ evidence is recorded separately in
  LRZ_TEST_RESULTS.json; local tests do not establish account access.

## [0.3.3+cluster.3] – 2026-09-19 (local build)

### Fixed
- DSS discovery only offers assigned container paths, excluding mounted filesystem
  roots and home directories. An empty container list is distinguished from an
  unrecognized or failed discovery report.
- The guided storage selector rejects filesystem roots, home and scratch paths.

### Validation
- All 133 automated tests passed, including 17 storage regression cases based on
  the reported empty-container output. See the separate live LRZ access report
  for account-specific results; this test does not run FEABAS or upload images.

## [0.3.3+cluster.2] – 2026-09-19 (local build)

### Added
- Persistent per-project cluster mode: the normal Run buttons use LRZ; green accents
  and an execution banner identify the selected backend.
- Guided SSH/MFA, DSS discovery, private FEABAS environment setup, official Globus
  browser login, verified synchronization, transfer recovery and return downloads.
- Bounded section concurrency combined with workers inside each section, Teramem
  resource support and observed memory reporting.
- Remote preprocessing, mask workers, shared settings, previews, models, logs and
  versioned exports; active jobs survive closing and reopening the interface.

### Fixed
- Missing transfer dependency in source launch environments and the packaged Windows app.
- Portable paths for mirrored Windows results, stale downstream results after settings
  changes, large input staging, and preservation of local edits during preview refresh.
- Empty preprocessing inputs now fail clearly; remote preprocessing selection does
  not fall back to raw data because its outputs are absent from the PC.

### Validation
- 116 tests passed; the full 13-command synthetic FEABAS pipeline passed with two
  simultaneous sections and two workers per section. Live LRZ verification is pending.

## [0.3.3+cluster.1] – 2026-09-18 (local build)

### Added
- Separate **Pipeline → Run on cluster…** window: LRZ SSH/MFA, portable input snapshots,
  single-node Slurm resource presets, preview, submission receipts, job history, status,
  cancellation, logs and explicit small-file result downloads. Workstation controls remain local.
- Cluster setup/data-transfer guide. Raw image data stays out of small job uploads.
- Offline tests including a local SSH server exercising password/key plus MFA.

### Fixed
- Source launchers now report missing cluster dependencies in their selected environment.
  Opening the cluster window without Paramiko shows a repair command for that exact Python
  instead of an unhandled import error; workstation pages remain usable.
- A missing executable could deadlock the local job queue. Log-file creation failures now also
  finish the job and let queue error handling run.
- Headless pipeline timeouts now stop silent subprocess trees as well as processes that print output.
- Windows packaging isolates DLL discovery from unrelated programs on PATH; an incompatible
  Poppler ICU library could otherwise make the bundled Qt interface fail to start.
- The module/frozen entry point now returns failures to the caller, so a failed self-check
  no longer reports process exit code zero.

This is a local modification of upstream 0.3.3, not an upstream release. Live LRZ execution
requires the user's account, DSS allocation and FEABAS environment and has not been verified.

## [0.3.3] – 2026-09-17

### Added
- CI tests Python 3.13 and 3.14 as well (lint, tests, offscreen render, wheel), on Ubuntu and Windows.
- Log dock: a three-level detail switch instead of the *only warnings/errors* box — *messages only*
  (the workbench's own lines plus every process error), *messages + warnings*, *full log*. The choice
  is remembered in the settings.
- *Help → Workbench manual* (F1) opens the user guide; the HTML guide is now bundled in the package
  (`feabas_workbench/resources/user_guide.html`, written by `tools/build_guide_html.py` alongside
  `docs/user_guide.html`), so it opens offline from a wheel or the frozen build; the online guide is
  the fallback. *Help* is now: Workbench manual, Workbench on GitHub · FEABAS on GitHub, FEABAS paper
  · About.
- The first log line and the About box name the folder the app runs from, so an old checkout
  shadowing a newer install (`python -m feabas_workbench` from inside it) is visible at once.

### Changed
- Every process the workbench starts gets `OPENCV_LOG_LEVEL=ERROR` unless the environment sets it:
  OpenCV's WARN lines about unknown private TIFF tags (34682/34683 in Thermo Maps tiles) were printed
  once per tile per step and drowned the log.

### Fixed
- `tools\install.bat`: the micromamba download on a PC without any package manager now calls Windows'
  own `curl.exe` and `tar.exe` in `System32` by full path. With a GNU `tar` earlier on `PATH` (Git Bash,
  MSYS2, Cygwin) the extraction failed with "Cannot connect to C: resolve failed".

## [0.3.2] – 2026-09-17

### Added
- Published on PyPI: `pip install feabas-workbench`. The release workflow uploads the wheel and sdist
  through PyPI trusted publishing after the GitHub Release; README links are made absolute for the
  PyPI page (`tools/absolutize_readme.py`).
- The FEABAS paper (Wu & Lichtman, 2026, bioRxiv, doi:10.64898/2026.06.07.730510) is cited in the
  README, the user guide, `CITATION.cff`, the third-party notices and the app's About box; *Help* has
  links to the FEABAS repository, the paper and the workbench repository.

### Changed
- README and user guide brought in line: how to obtain the workbench (Windows exe, wheel from the
  Releases page, source; not on PyPI), the fresh-PC routes in both, the manual environment commands in
  the guide instead of a dangling reference to the README, `--selfcheck` in the flag table, current CI
  description, and where the fine compare distance / tissue settings / interface switch are stored.

## [0.3.1] – 2026-09-16

### Fixed
- Setup → *Install fw-feabas* / *Install fw-dl* failed at the pip step when run from the frozen
  Windows exe (it tried to use the exe as a Python interpreter). The pip installs now run inside the new
  environment through `micromamba run -n …` / `conda run --no-capture-output -n …`, with streamed output,
  and the environment's interpreter is looked up afterwards.
- `tools\install.bat` on a PC without any conda/mamba/micromamba now downloads a standalone micromamba
  (with Windows' own `curl` and `tar`) instead of giving up.
- User guide: what to do on a fresh Windows PC without Python (exe route and installer route).

## [0.3.0] – 2026-09-16

### Added
- Synthetic demo dataset and project (`python -m feabas_workbench.core.synthetic DIR`) and an
  end-to-end runner (`tools/run_demo_pipeline.py`) that drives every FEABAS step on it; CI now runs
  the whole pipeline on Linux on every commit and renders the page screenshots on a real project.
  The Project-page smoke test runs on the synthetic tiles instead of being skipped.
- `core.pipeline` with the ordered standard step list, shared by the runner and the GUI.
- Frozen Windows build (PyInstaller): built and self-checked in CI on every push, attached to each
  GitHub Release as `FEABAS-Workbench-<tag>-windows-x64.zip`; `feabas-workbench --selfcheck report.json`
  verifies any installation without opening a window.
- `ruff check` (pyflakes level) in CI; all README screenshots regenerated consistently.
- *Pipeline → Run the standard pipeline…* (Ctrl+R): queues every not-yet-done step of a plain run
  (stitch, thumbnails, coarse and fine alignment, optionally the PNG render) in order and stops at the
  first failure. The dialog shows the mip levels the run will use and can stop after the thumbnails so
  masks (folds, tissue) can be made by hand before the alignment. CI runs it through the real job
  queue on the synthetic dataset (`tools/run_demo_pipeline_gui.py`).
- Every CI run offers the zipped frozen Windows build as an artifact (kept for a week).

### Changed
- Alignment page: *Quality check* is step 3; *Test on subset* is an optional, unnumbered tab (it comes
  before a real run, not after it).

### Fixed
- Thumbnail mip level 0 (small sections) with the default high-pass filter made FEABAS's thumbnail
  step die with an AssertionError; the workbench now switches the high-pass off at mip 0 wherever
  it sets the mip (Project page, Masks page, synthetic projects) and says so.
- Expected pair counts of the fine and coarse matching steps follow the compare distance everywhere.

## [0.2.0] – 2026-09-16

### Added
- Masks: two new tissue methods — *detect a uniform frame (black / white) from the outside in* (peels
  black padding, a saturated white rim or any flat grey layer by layer; thin streaks of the frame colour
  stay tissue so they can be labelled as folds) and *fixed margins from the image edge* with a live
  preview. White regions inside the section can be excluded like black ones.
- Fine alignment has its own compare distance (written to `align/match_name.txt`, FEABAS's pair list,
  refreshed before every fine step).
- Setup → Interface switch for the experimental structure-guided alignment tab (hidden by default).
- `tools/install.bat` / `install.sh` record the interpreter they installed into in
  `start_gui.local.bat` / `.sh`; the launchers read it first and fall back to discovery.
- `CITATION.cff`, `NOTICE`, `CHANGELOG.md`; a release workflow that builds the wheel and attaches it to
  the GitHub Release when a `v*` tag is pushed; Dependabot for the GitHub Actions.

### Changed
- Masks page: one method selector that shows only the chosen method's settings, tooltips on every
  control, clean-up settings renamed to what they do (*drop tissue pieces smaller than px*, *fill holes
  up to px*), folds card hides irrelevant rows, tabs numbered, viewer buttons in two rows.
- Alignment page: tabs numbered in workflow order; tooltips on all coarse and fine settings.
- Preprocessing: the denoising card shows the everyday controls, the rest under *Advanced settings*.
- Launchers and installers search conda / mamba / micromamba in many more places (`PATH`,
  `CONDA_EXE` / `MAMBA_EXE`, install roots on `C:`, `D:`, `E:`), `--envs` and `FW_DEBUG=1` help.
- Progress of *Make thumbnails* counts the stitched-section mip levels (the slow part) as well as the
  thumbnails; full FEABAS runs report absolute output counts, so a re-run of a half-done step starts
  the bar half full.
- Projects store the bundled fold checkpoint as `"bundled"` instead of an absolute path, so they
  survive a move to another machine or a different install location.
- License changed from MIT to Apache-2.0 with a NOTICE file (author attribution travels with every
  redistribution). FEABAS stays MIT.

### Fixed
- Log panel: *autoscroll* off now really keeps the view where it is.
- Thumbnail progress bar stuck at 0 during mip-mapping.
- `start_gui.bat` from the repository did not find environments under `%USERPROFILE%\micromamba\envs`.
- `install.bat` re-created an existing environment with micromamba (its `env list` format differs
  from conda's) and did not find a conda on another drive.
- Training progress lines glued onto tqdm output were not recognised (N2V training showed no progress).
- Process abort at exit ("QThread: Destroyed while thread is still running") when a window was closed
  within 200 ms of start.

## [0.1.0] – 2026-09-14

First public version: project setup, preprocessing (histogram matching, N2V denoising), stitching,
masks with the bundled fold U-Net, coarse and fine alignment with sandbox test runs, structure-guided
alignment, export to VAST / Neuroglancer precomputed.
