# 1216 research baseline

This repository contains a curated 1216 portfolio snapshot. The research application requires external assets; see DEMO.md for the portable demo.

- The source layout and algorithms are retained; original research files are untouched.
- Lab-specific absolute paths and identifying directory names were replaced with illustrative paths under `/opt/agentic-visual-inspection/`. They are **not** provisioned or verified locations. Configure the environment variables and external resources before attempting live execution.
- Model weights, model caches, generated WinCLIP memory banks, ChromaDB, uploads and logs are not included. The original `README_1216.md` describes the research environment, not a verified installation guide.
- The external VisA inference/segmentation scripts, MVAD implementation and checkpoints, canvas frontend build, and test observation fixture (`tests/example.json`) are not included in this snapshot.
- Python sources were syntax-checked for Python 3.9; runtime/model tests have not been executed in the upload environment.
- Review third-party code/data/model licenses, privacy and Git history before any public release. The vendored canvas wrapper is retained for dependency analysis; its distribution rights and frontend assets require verification.

The portable Replay and Hybrid modes are documented in DEMO.md.
