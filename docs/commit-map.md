# Commit map: local history before the public import

The repository was a local Git repository until 7 December 2026. Before the first push to
GitHub the author and committer identity of the 12 existing commits was rewritten (to the
GitHub account and its no-reply address). The file trees, the commit messages and the author
and commit dates are unchanged, but the commit identifiers changed.

Result files under `reports/` that were written before the import, the lineage tags of the
model versions registered before the import (`git_commit`), and the issue logs under
`docs/issues/` name the old identifiers. This table maps them to the commits in this
repository.

| Old commit (local, before the import) | Commit in this repository | Subject |
|---|---|---|
| `3ecb7d3d24baa90840554ed3de86ee1364178e88` | `64f57705bdd641806828887349476b73b319c507` | Scaffold repository, pinned environment and shared modules |
| `fcb0c929843f494844ba52176fe6fec1dfb423d0` | `491c09b908c4867c834a65aa4fcaa403bcc7b9ca` | Add data ingestion, DVC versioning and data-quality profiling (FR1) |
| `1fae95d285030ce2d9c1e2e3f4420f6de4a817ce` | `4a9d5821c3639c4c22c7bb925804173f1490e48a` | Add versioned data contract and batch validation (FR2) |
| `0c1dfb776c6ccc74e1f1c5c6ab79d8dae73ebe66` | `6aa4a01b0996fa6830f82d6708c3d865d5fdb1db` | Add shared feature library for training and serving |
| `1b4c1d34f6090f9ac6e4a047f31f923de18f04e9` | `a9215f4cb56cb5e3049553f50746a323c6783dd9` | Add model wrapper, training pipeline, promotion gate and registry commands |
| `246b66fcbc32b2b34d697c10b01d2c27a4cd3880` | `8ca570548b6c452e882129ec2228a8523ce1c276` | Add the local Docker Compose platform, images, smoke DAG and footprint script |
| `b8596a7bbad82aff2bcb982aa7da7d806a633227` | `b3aa040be842aaaf5bf102f897789bb5d071c39c` | Add the model serving API and its container image |
| `fcd185c082a70fbcaa09240532706a4e507cf47b` | `efce01aff95f805c67c9e3c2198236f91f2cbd76` | Add cost country to the training config and one MLflow client setup helper |
| `5cea85ba88ac7a1ddbc97797c96500d3daf9cc69` | `c0103a8ead7ef9ae5e958f23923a58a0adb45695` | Add the first part of the evaluation harness and its robustness checks |
| `ab6d2272bb7d2fed3eda8753f56e6e68affeeaff` | `3f3ccaecddd8b8c3996452d9d3103ff53dcf1ce3` | Add the kind cluster, core manifests, model API Helm chart and bootstrap script |
| `210c5dfc888136479b14398159fe1e346a8b279d` | `a705ea760a45a94ca8adca263c7689c09ab5437d` | Add the scripted end-to-end run on the Compose platform |
| `47a8255be09146c22fb43a31374c5c5035502a4d` | `67283f2e8476876f02d80f4cdb72ae62f3d495e4` | Add the CI skeleton and the local CI runner |
