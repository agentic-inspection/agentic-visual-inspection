# Tests and validation

Run commands from the repository root.

## Automated unit tests

- `python -m unittest discover -s tests -p "test_wc_review.py" -v` — review parser, 28 cases; standard library only.
- `python -m unittest discover -s tests -p "test_troubleshooting.py" -v` — mocked agent pipeline, requires project Python dependencies.
- `python -m unittest discover -s tests -v` — both suites once dependencies are installed.

## Manual integration checks

The scripts in `tests/manual/` are intentionally named `check_*.py` so they are not automatically collected by ordinary unittest or pytest discovery. Run them explicitly, e.g. `python tests/manual/check_wc_engine.py`. They require the research datasets, pretrained models, feature caches or memory assets as appropriate. The old standalone WinCLIP visualization check also requires a sample image. Paths/defaults still need configuration for a new machine; these checks have not been validated outside the research environment.

`tests/verify_server.py` can replay an observation supplied with `--case` or analyze an actual image with `--image`; it needs a configured LLM and associated resources. The original example JSON is not included.

The 1031 and 1206 whole-page tests are retained on the private `main` research branch only because they explicitly load entrypoints absent from 1216. Do not treat their historic results as tests of the current app.
