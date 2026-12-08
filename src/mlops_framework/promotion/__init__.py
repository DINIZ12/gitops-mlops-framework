"""Promotion through Git: GitHub App pull requests and the watch of the canary release.

Modules: :mod:`.http` (transport with bounded retries), :mod:`.github` (App authentication
and the REST calls), :mod:`.values` (edit of one scalar in a YAML file), :mod:`.service`
(open, wait-merge, revert, publish-pointer), :mod:`.rollout` (watch of the Argo Rollouts
``Rollout``), :mod:`.cli` (``mlops promotion ...``). Nothing here imports MLflow at module
level, so ``mlops --help`` stays fast.
"""

from __future__ import annotations
