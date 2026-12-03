# Fine-tuned NLP4Pheno models

| Network | Training snapshot | Model availability |
| --- | --- | --- |
| [v2 · 2026-09-04](https://danielzmbp.github.io/nlp4pheno-network/?version=v2) | [48a51fa](https://github.com/danielzmbp/NLP4Pheno/tree/48a51fa906d1314d46e38ada9e21f4a2ecf7ba4f), 4,224 reviewed tasks | 8 entity recognizers and 16 binary relation classifiers. Public weights pending. [Release specification](network-v2.json) |
| [v1 · 2025-10-29](https://danielzmbp.github.io/nlp4pheno-network/?version=v1) | [Manuscript code](https://github.com/danielzmbp/NLP4Pheno/releases/tag/v0.1.0) | The [dataset archive](https://zenodo.org/records/17474463) provides predictions, not the original fine-tuned weights. |

## Releasing another version

1. Add a versioned JSON specification (see `network-v2.json`). Pin the actual
   training code, upstream checkpoint revision, gold export, article map and
   frozen split hashes. A corpus-only update can reference a prior model
   revision without repackaging or retraining.
2. Stage from the immutable training run, not its prediction folder. Allow
   at least 35 GB free for another package of this size. On NBI run this in
   a CPU **batch job**, with the Python 3.11 training environment activated:

   ```sh
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/package_model_release.py \
     "$RUN" model_releases/network-v2.json "$STAGE/network-v2"
   ```

   The destination must be new. Every staged checkpoint must pass local-only
   loading, a finite-logit forward pass, and source/copy checksum verification.
   The package contains only inference files, aggregate metrics, the model
   card, upstream license and a SHA-256 manifest. A failed check leaves a
   separate `.partial` directory, never a completed package.
3. Use a write-enabled Hugging Face credential stored privately. Do not
   store tokens in this repository, shared project caches, command lines, or
   Slurm logs. From an **internet-enabled download queue** job, run:

   ```sh
   python scripts/publish_model_release.py "$STAGE/network-v2" OWNER/NLP4Pheno
   ```

   The publisher checks the local manifest, sends one commit, verifies remote
   file digests, then tags that exact commit. A retry reuses uploaded objects.
   Existing release tags are verified and never moved. A change to the set
   of heads that would leave obsolete files requires explicit review.
4. Record the returned immutable Hub URL alongside the network version here,
   in its GitHub release and in the explorer release registry. Retain prior
   tags. Cite the model revision, not just the repository's latest branch.
