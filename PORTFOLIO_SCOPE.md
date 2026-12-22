# Portfolio branch scope

This repository contains a curated snapshot of the 1216 research project. The original research baseline and history remain in a separate private repository.

- Kept the application, model interfaces, shared WinCLIP dependencies, memory builder, seed builder, segmentation export, and three result visualization/summary scripts (`summarize_categories.py`, `summarize_sim.py`, `visualize.py`).
- Research-only experimental scripts and scheduler shells, older PatchCore implementation, unused GT schema, and outdated whole-app tests are retained in the separate research repository.
- The visualization scripts read existing experimental output files, which are not included. Segmentation export requires the appropriate precomputed training/evaluation artifacts.
- Some shared modules have experiment-related names (e.g. `simulate.py`, `baselines.py`, `seg_gt_calib.py`); they remain because the running app imports them transitively. Their extraction is a later refactoring task.
- Tests are grouped under `tests/`; asset-dependent checks are manual. See `tests/README.md`.

**Public release:** Review third-party licenses, media and data before changing repository visibility.\n