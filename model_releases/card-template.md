---
library_name: transformers
base_model: BASE_MODEL
language: [en]
license: apache-2.0
tags: [biolinkbert, token-classification, text-classification]
---

# NLP4Pheno · RELEASE_TAG

These fine-tuned BioLinkBERT models produced the NLP4Pheno network dated
NETWORK_DATE. They are not the original 2025 manuscript checkpoints.
They extract mentions and candidate relationships from English scientific
text. A prediction is a statement about the text, not a verified biological
property. Performance varies by entity and relation; see the per-head held-out
metrics in `metrics/`. The frozen evaluation tasks are not an independent
sample of all PMC literature. No training sentences are included in this package.

The heads are separate models. Choose one subfolder from `manifest.json`.
For example, load the phenotype recognizer from the tagged revision:

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification

repo = "YOUR_NAMESPACE/NLP4Pheno"  # this model repository
args = dict(revision="RELEASE_TAG", subfolder="ner/phenotype")
tokenizer = AutoTokenizer.from_pretrained(repo, **args)
model = AutoModelForTokenClassification.from_pretrained(repo, **args)
```

NER logits are B (0), I (1), O (2); the entity type comes from the subfolder.
RE heads use `AutoModelForSequenceClassification`: class 0 is negative and
class 1 is positive for the one directed relation in the manifest. Replace
both nonoverlapping mentions in the **same** sentence with their typed markers
before tokenizing, e.g. `@STRAIN$ grows on @MEDIUM$.`. Do not pass an unmarked
sentence to an RE head. For production tokenization, pairing and thresholds
use the [pipeline at training time](https://github.com/danielzmbp/NLP4Pheno/tree/TRAINING_COMMIT).

Base weights and tokenizer: [BASE_MODEL](https://huggingface.co/BASE_MODEL/tree/BASE_REVISION),
from Yasunaga et al., [LinkBERT](https://arxiv.org/abs/2203.15827).
The released weights are modified by supervised fine-tuning on GOLD_TASKS
reviewed tasks. We distribute this model package under Apache-2.0 (see
`LICENSE`); the separate pipeline code is MIT-licensed. See the
[NLP4Pheno paper](https://doi.org/10.1093/nargab/lqaf174) and
[versioned network explorer](https://danielzmbp.github.io/nlp4pheno-network/).
