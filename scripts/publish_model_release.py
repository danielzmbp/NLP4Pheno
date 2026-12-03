"""Publish a validated model package to its dedicated Hub repo and pin a tag."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from huggingface_hub.hf_api import HfApi, RepoFile
from huggingface_hub.errors import RepositoryNotFoundError

from package_model_release import FILES, digest


def inventory(folder, manifest):
    paths = {"README.md", "LICENSE", "metrics/aggregated_eval.tsv", "metrics/all_metrics.tsv"}
    for model in manifest["models"]:
        sub = model["subfolder"]
        if not re.fullmatch(r"(ner|re)/[a-z_-]+", sub):
            raise ValueError(f"Invalid subfolder: {sub}")
        paths.update(f"{sub}/{name}" for name in FILES)
    if paths != set(manifest["files"]):
        raise ValueError("Manifest does not correspond to the inference-only allowlist")
    for name in paths:
        entry = manifest["files"][name]
        p = folder / name
        if p.stat().st_size != entry["bytes"] or digest(p) != entry["sha256"]:
            raise ValueError(f"Staged artifact changed: {name}")
    return paths | {"manifest.json"}


def verify_hub(api, repo, revision, folder, paths, manifest):
    remote = {e.path: e for e in api.list_repo_tree(repo, recursive=True, revision=revision)
              if isinstance(e, RepoFile)}
    if set(remote) - {".gitattributes"} != paths:
        raise ValueError("Hub snapshot differs from the package allowlist")
    for name in paths:
        p, entry = folder / name, remote[name]
        if entry.lfs:
            expected = manifest["files"][name]["sha256"] if name != "manifest.json" else digest(p)
            correct = entry.lfs.sha256 == expected
        else:
            # Git blobs include a type/length header in their object ID.
            h = hashlib.sha1(f"blob {p.stat().st_size}\0".encode())
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            correct = entry.blob_id == h.hexdigest()
        if entry.size != p.stat().st_size or not correct:
            raise ValueError(f"Hub verification failed: {name}")


def publish(folder, repo):
    if not re.fullmatch(r"[\w.-]+/NLP4Pheno", repo):
        raise ValueError("Specify the approved owner of the dedicated NLP4Pheno model repository")
    manifest = json.loads((folder / "manifest.json").read_text())
    tag = manifest["tag"]
    if not re.fullmatch(r"network-v[0-9]+(?:[.-][a-zA-Z0-9]+)*", tag):
        raise ValueError(f"Invalid release tag: {tag}")
    paths = inventory(folder, manifest)
    api = HfApi(token=True)
    api.whoami()
    try:
        info = api.model_info(repo, token=True)
    except RepositoryNotFoundError:
        api.create_repo(repo, repo_type="model", private=False, exist_ok=False)
        info = api.model_info(repo)
    if info.private:
        raise ValueError("Existing repository is private; its visibility was not changed")
    tags = {ref.name: ref.target_commit for ref in api.list_repo_refs(repo).tags}
    if tag in tags:
        verify_hub(api, repo, tags[tag], folder, paths, manifest)
        return tags[tag]
    existing = set(api.list_repo_files(repo, revision=info.sha)) - {".gitattributes"}
    if existing and ("manifest.json" not in existing or existing - paths):
        raise ValueError("Unexpected existing Hub files; review manually before publication")
    commit = api.upload_folder(repo_id=repo, folder_path=folder, allow_patterns=sorted(paths),
                               parent_commit=info.sha, commit_message=f"Release {tag}")
    verify_hub(api, repo, commit.oid, folder, paths, manifest)
    api.create_tag(repo, tag=tag, revision=commit.oid)
    if api.model_info(repo, revision=tag).sha != commit.oid:
        raise ValueError("Tagged Hub revision differs from the verified commit")
    return commit.oid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("repo", help="owner/NLP4Pheno")
    args = parser.parse_args()
    revision = publish(args.package, args.repo)
    print(f"Verified immutable revision: https://huggingface.co/{args.repo}/tree/{revision}")
