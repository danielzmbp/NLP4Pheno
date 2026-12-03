# Fine-tuned NLP4Pheno models

| Network | Training snapshot | Model availability |
| --- | --- | --- |
| [v2 · 2026-09-04](https://danielzmbp.github.io/nlp4pheno-network/?version=v2) | [48a51fa](https://github.com/danielzmbp/NLP4Pheno/tree/48a51fa906d1314d46e38ada9e21f4a2ecf7ba4f), 4,224 reviewed tasks | [Download the eight NER models](https://huggingface.co/shishiox/NLP4Pheno/tree/network-v2-ner). The 16 relation classifiers used for the network are not included. [Verified Hub revision](network-v2-ner-hub.json) · [Training specification](network-v2.json) |
| [v1 · 2025-10-29](https://danielzmbp.github.io/nlp4pheno-network/?version=v1) | [Manuscript code](https://github.com/danielzmbp/NLP4Pheno/releases/tag/v0.1.0) | The [dataset archive](https://zenodo.org/records/17474463) provides predictions, not the original fine-tuned weights. |

## Using the v2 NER release

Choose one entity subfolder from the [NER manifest](https://huggingface.co/shishiox/NLP4Pheno/blob/network-v2-ner/manifest.json).
The model card includes a loading example; each subfolder contains its own
weights, config and tokenizer. Pin `revision="network-v2-ner"` or use the
exact commit from the [publication receipt](network-v2-ner-hub.json).
The [held-out scores](https://huggingface.co/shishiox/NLP4Pheno/blob/network-v2-ner/metrics/aggregated_eval.tsv) are reported per recognizer.
This is a mention-extraction release, not a standalone reproduction of the network.

## Preparing another version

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
3. The internal training package and the public NER package have different
   scopes. For another NER release, select only the approved entity folders,
   their metrics, license, model card and matching manifest. Verify their
   digests against the training package before upload. Assign a new tag and
   verify the exact file list and digests without credentials. Never reuse
   or move an old release tag.
4. Record the returned immutable Hub URL alongside the network version here,
   in its GitHub release and in the explorer release registry. Retain prior
   tags. Cite the model revision, not just the repository's latest branch.
