# NLP4Pheno entity recognition models

The [eight v2 models on Hugging Face](https://huggingface.co/danielzmbp/NLP4Pheno/tree/network-v2-ner) mark words and phrases in scientific text. Each model recognizes one kind of entity: strain, species, phenotype, growth medium, isolation source, organism, compound, or disease.

For example, the growth-medium model marks **agar** in “The sample was grown on agar.” Load that recognizer in Transformers with:

```python
from transformers import AutoModelForTokenClassification, AutoTokenizer

repo = "danielzmbp/NLP4Pheno"
options = {"revision": "network-v2-ner", "subfolder": "ner/medium"}
tokenizer = AutoTokenizer.from_pretrained(repo, **options)
model = AutoModelForTokenClassification.from_pretrained(repo, **options)
```

Choose a different subfolder from the [model manifest](https://huggingface.co/danielzmbp/NLP4Pheno/blob/network-v2-ner/manifest.json) to recognize another entity type. The [evaluation table](https://huggingface.co/danielzmbp/NLP4Pheno/blob/network-v2-ner/metrics/aggregated_eval.tsv) gives precision, recall, and F1 for each model.

The September 2026 release uses training and evaluation splits drawn from 4,224 reviewed annotation tasks. For reproducibility, see the [training specification](network-v2.json) and the [exact Hugging Face revision](network-v2-ner-hub.json). The [2025 manuscript archive](https://zenodo.org/records/17474463) contains the predictions used in the original paper.

## Preparing another version

1. Add a versioned JSON specification (see `network-v2.json`). Pin the actual
   training code, upstream checkpoint revision, gold export, article map and
   frozen split hashes. A corpus-only update can reference a prior model
   revision without repackaging or retraining.
2. Stage from the saved training run, not its prediction folder. For a package
   the size of v2, allow at least 35 GB of free disk space. Run the following
   on a CPU machine with the Python 3.11 training environment activated:

   ```sh
   HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/package_model_release.py \
     "$RUN" model_releases/network-v2.json "$STAGE/network-v2"
   ```

   The destination must be new. Every staged checkpoint must pass local-only
   loading, a finite-logit forward pass, and source/copy checksum verification.
   The package contains only inference files, aggregate metrics, the model
   card, upstream license and a SHA-256 manifest. A failed check leaves a
   separate `.partial` directory, never a completed package.
3. For a new entity recognition release, package the selected entity folders,
   their metrics, license, model card and matching manifest. Verify their
   digests against the training package before upload. Assign a new tag and
   verify the exact file list and digests without credentials. Never reuse
   or move an old release tag.
4. Record the returned immutable Hub URL alongside the network version here,
   in its GitHub release and in the explorer release registry. Retain prior
   tags. Cite the model revision, not just the repository's latest branch.
