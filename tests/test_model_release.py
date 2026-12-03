import hashlib
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from package_model_release import digest


def test_network_v2_pins_training_inputs():
    spec = json.loads((ROOT / "model_releases/network-v2.json").read_text())
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    # Check the versioned inputs even if the default configuration changes.
    for path, pin in [
        ("label/project-10-reviewed-2026-09-02-network-disagreement-pass.json", "gold_sha256"),
        ("label/annotation_pmc_matches_2026-09-02.parquet", "article_map_sha256"),
        ("label/frozen_splits_gold4061_4a6ea98.json", "split_sha256"),
    ]:
        assert digest(ROOT / path) == spec[pin]
    for name in ("input_file", "annotation_pmc_matches_file", "frozen_split_manifest"):
        assert (ROOT / cfg[name]).is_file()


def test_publisher_rejects_extras_and_changed_bytes(tmp_path):
    pytest.importorskip("huggingface_hub")
    from publish_model_release import inventory
    from package_model_release import FILES

    paths = ["README.md", "LICENSE", "metrics/aggregated_eval.tsv", "metrics/all_metrics.tsv",
             *[f"ner/strain/{name}" for name in FILES]]
    manifest = {"models": [{"subfolder": "ner/strain"}], "files": {}}
    for path in paths:
        f = tmp_path / path
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(b"model")
        manifest["files"][path] = dict(bytes=5, sha256=digest(f))
    assert inventory(tmp_path, manifest) == set(paths) | {"manifest.json"}
    manifest["files"]["training_args.bin"] = {}
    with pytest.raises(ValueError, match="allowlist"):
        inventory(tmp_path, manifest)
    del manifest["files"]["training_args.bin"]
    (tmp_path / "ner/strain/config.json").write_bytes(b"other")
    with pytest.raises(ValueError, match="changed"):
        inventory(tmp_path, manifest)


def test_verify_uploaded_objects(tmp_path):
    pytest.importorskip("huggingface_hub")
    from huggingface_hub.hf_api import RepoFile
    from publish_model_release import verify_hub

    paths = {"model.safetensors", "manifest.json"}
    for path in paths:
        (tmp_path / path).write_bytes(b"abc")
    sha = hashlib.sha256(b"abc").hexdigest()
    lfs = RepoFile(path="model.safetensors", size=3, oid="pointer",
                   lfs={"oid": sha, "size": 3, "pointerSize": 128})
    small = RepoFile(path="manifest.json", size=3, oid=hashlib.sha1(b"blob 3\0abc").hexdigest())

    class API:
        def list_repo_tree(self, *args, **kwargs):
            return [lfs, small]

    manifest = {"files": {"model.safetensors": {"sha256": sha}}}
    verify_hub(API(), "test", "commit", tmp_path, paths, manifest)
    small.blob_id = "changed"
    with pytest.raises(ValueError, match="manifest.json"):
        verify_hub(API(), "test", "commit", tmp_path, paths, manifest)
