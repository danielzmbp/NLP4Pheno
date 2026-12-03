"""Stage only inference artifacts, then reload and exercise every head offline."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import yaml


FILES = ("config.json", "model.safetensors", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json", "vocab.txt")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def smoke(folder, family):
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoModelForTokenClassification, AutoTokenizer)

    args = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, **args)
    cls = AutoModelForTokenClassification if family == "ner" else AutoModelForSequenceClassification
    model, info = cls.from_pretrained(folder, use_safetensors=True, output_loading_info=True, **args)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete model load: {folder.name}: {info}")
    if family == "ner" and model.config.id2label != {0: "B", 1: "I", 2: "O"}:
        raise ValueError(f"Unexpected token label map: {folder.name}")
    text = "The culture was described." if family == "ner" else "@STRAIN$ was described with @MEDIUM$."
    tokens = tokenizer(text, return_tensors="pt")
    with torch.inference_mode():
        logits = model.eval()(**tokens).logits
    expected = (1, tokens.input_ids.shape[1], 3) if family == "ner" else (1, 2)
    if tuple(logits.shape) != expected or not torch.isfinite(logits).all().item():
        raise ValueError(f"Invalid logits: {folder.name}")


def package(run, spec_path, out):
    spec = json.loads(spec_path.read_text())
    config = yaml.safe_load((run / "config.yaml").read_text())
    commit = (run / "RUN_COMMIT").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{7,40}", commit) or not spec["training_commit"].startswith(commit):
        raise ValueError("Wrong training run")
    for key, pin in (("input_file", "gold_sha256"), ("annotation_pmc_matches_file", "article_map_sha256"),
                     ("frozen_split_manifest", "split_sha256")):
        if digest(run / config[key]) != spec[pin]:
            raise ValueError(f"Wrong {key}")
    base = run / "resources/models" / spec["base_model"].split("/")[-1] / ".cache/huggingface/download"
    if (base / "pytorch_model.bin.metadata").read_text().strip().splitlines()[0].strip() != spec["base_revision"]:
        raise ValueError("Wrong base checkpoint revision")
    if out.exists():
        raise FileExistsError(out)
    # A failed or interrupted stage must never look ready to publish.
    stage = out.with_name(out.name + ".partial")
    stage.mkdir(parents=True, exist_ok=False)
    models = []
    for family, src, summary in (("ner", "NER_output", "aggregated_eval.tsv"),
                                 ("re", "REL_output", "all_metrics.tsv")):
        labels = config["ner_labels" if family == "ner" else "rel_labels"]
        for label in labels:
            if not re.fullmatch(r"[A-Z_]+(?:-[A-Z_]+:[A-Z_]+)?", label):
                raise ValueError(f"Invalid label: {label}")
            sub = family + "/" + label.lower().replace(":", "--")
            target = stage / sub
            target.mkdir(parents=True)
            for name in FILES:
                original = run / src / label / name
                dest = target / name
                shutil.copyfile(original, dest)
                if digest(original) != digest(dest):
                    raise IOError(f"Staged copy differs: {sub}/{name}")
            smoke(target, family)
            models.append(dict(label=label, subfolder=sub))
            print(f"Validated {len(models)} heads: {sub}", flush=True)
        (stage / "metrics").mkdir(exist_ok=True)
        shutil.copyfile(run / src / summary, stage / "metrics" / summary)
    assets = Path(__file__).resolve().parents[1] / "model_releases"
    card = (assets / "card-template.md").read_text()
    for marker, key in (("BASE_MODEL", "base_model"), ("BASE_REVISION", "base_revision"),
                        ("RELEASE_TAG", "tag"), ("NETWORK_DATE", "network_date"),
                        ("TRAINING_COMMIT", "training_commit"), ("GOLD_TASKS", "gold_tasks")):
        card = card.replace(marker, str(spec[key]))
    (stage / "README.md").write_text(card)
    shutil.copyfile(assets / "Apache-2.0.txt", stage / "LICENSE")
    files = {p.relative_to(stage).as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)}
             for p in sorted(stage.rglob("*")) if p.is_file()}
    (stage / "manifest.json").write_text(json.dumps({**spec, "models": models, "files": files},
                                                   indent=2) + "\n")
    stage.rename(out)
    print(f"READY {out} ({len(models)} tested heads)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "spec", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    package(args.run, args.spec, args.output)
