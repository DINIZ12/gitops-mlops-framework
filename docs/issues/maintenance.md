# Issue log — maintenance (shared files: pyproject, configs, cross-cutting helpers)

### Adding `harness` to ruff's `src` list does not make `import harness` first-party
- Stage: implementation / pyproject.toml (ruff)
- Detected: a scratch project with a root `harness/__init__.py` and a test file doing `import os`, `import harness`, `import mlops_framework`. With `src = ["src", "tests", "harness"]`, `ruff check` reported 1 isort error (I001): `harness` was sorted as a third-party import. With `src = ["src", "tests", "."]` the same file passed.
- Cause: ruff's `src` lists the directories that contain first-party packages, not the packages themselves. So `"harness"` makes `harness/<x>` first-party, not `harness`. The repo's explicit `src` list leaves out `.`, so a root package is not found at all.
- Resolution: kept `src` unchanged and added `harness` to `[tool.ruff.lint.isort] known-first-party`. Ruff already lints a root `harness/` folder, because there is no `include` restriction and `extend-exclude` only lists `data`, `mlruns` and `mlartifacts`. Pytest gets `pythonpath = ["tests", "."]`.
- Verification: the same scratch project with `known-first-party = ["mlops_framework", "harness"]` gives `All checks passed!`, and `ruff check --show-files .` lists `harness/__init__.py`. In the repo, `uv run ruff check .` gives `All checks passed!` and `uv run pytest -q -p no:cacheprovider` gives `509 passed, 11 deselected`.
