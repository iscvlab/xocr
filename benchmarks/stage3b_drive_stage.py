#!/usr/bin/env python3
"""Stage 3B Google Drive Packager, External Path Validator & Backoff Uploader."""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tarfile
import time
from pathlib import Path

DEFAULT_ACCOUNT = "tanfasantia@gmail.com"
MAX_RETRIES = 5
_HTTP_5XX_RE = re.compile(r"\b5\d\d\b")
_HTTP_FATAL_RE = re.compile(r"\b(?:401|404)\b")


def assert_outside_repo(
    raw_path: str | Path,
    repo_root: str | Path,
    *,
    label: str = "output_dir",
    create: bool = False,
) -> Path:
    """Canonical L-03 external-directory validator rejecting paths inside the git repo."""
    target = Path(raw_path).expanduser().resolve()
    repo = Path(repo_root).expanduser().resolve()
    if target == repo or target.is_relative_to(repo):
        raise RuntimeError(f"{label} must reside outside the xocr git root ({repo}): {target}")
    if create:
        target.mkdir(parents=True, exist_ok=True)
    return target


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def pack_stage_archives(repo_root: Path, dataset_dir: Path | None, out_dir: Path) -> dict:
    """Pack scripts and open dataset slices into <=2 .tar archives outside repo_root."""
    repo_resolved = Path(repo_root).expanduser().resolve()
    safe_out = assert_outside_repo(out_dir, repo_resolved, label="stage_out_dir", create=True)
    archives = []

    scripts_tar = safe_out / "xocr_o1_scripts.tar"
    with tarfile.open(scripts_tar, "w") as tf:
        for rel in (
            "ocr_runner.py",
            "backends",
            "benchmarks/stage3b_drive_stage.py",
            "benchmarks/run_open_aec_benchmark.py",
            "benchmarks/colab_o1_vlm_benchmark.py",
        ):
            src = repo_resolved / rel
            if src.exists():
                tf.add(src, arcname=rel)
    archives.append({"name": scripts_tar.name, "path": str(scripts_tar), "sha256": sha256_file(scripts_tar)})

    if dataset_dir and Path(dataset_dir).is_dir():
        data_tar = safe_out / "xocr_o1_datasets.tar"
        with tarfile.open(data_tar, "w") as tf:
            tf.add(Path(dataset_dir), arcname="datasets")
        archives.append({"name": data_tar.name, "path": str(data_tar), "sha256": sha256_file(data_tar)})

    assert len(archives) <= 2, f"Expected <=2 tar archives, got {len(archives)}"
    manifest_path = safe_out / "o1_stage_manifest.json"
    manifest = {
        "archives": archives,
        "checksums": {a["name"]: a["sha256"] for a in archives},
        "manifest_path": str(manifest_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_gdrive_with_backoff(cmd: list[str], account: str, dry_run: bool = True, rng=None) -> dict:
    """Run gdrive CLI with runtime-seeded jittered backoff on 403/429/500-599 and fail-fast on 401/404."""
    env = dict(os.environ)
    env["AGY_ACCOUNT"] = account
    if dry_run:
        return {"status": "dry_run", "cmd": cmd, "account": account}

    rand = rng if rng is not None else random.SystemRandom()
    for attempt in range(MAX_RETRIES + 1):
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, shell=False)
        if proc.returncode == 0:
            return {"status": "ok", "attempt": attempt, "stdout": proc.stdout.strip()}
        msg = f"{proc.stdout}\n{proc.stderr}".lower()
        if _HTTP_FATAL_RE.search(msg):
            raise RuntimeError(f"Non-retryable gdrive error ({proc.returncode}): {proc.stderr.strip()}")
        retryable = (
            "403" in msg
            or "ratelimitexceeded" in msg
            or "429" in msg
            or bool(_HTTP_5XX_RE.search(msg))
        )
        if not retryable or attempt >= MAX_RETRIES:
            raise RuntimeError(f"gdrive failed after {attempt} retries: {proc.stderr.strip()}")
        delay = min(32.0, (2 ** attempt) + rand.uniform(0.1, 1.0))
        time.sleep(delay)
    raise RuntimeError("Unreachable backoff exit")


def build_upload_commands(manifest: dict, notebook_path: Path, parent_id: str | None = None) -> list[list[str]]:
    """Build gdrive mutate upload commands (archives, o1_stage_manifest.json, and Colab .ipynb)."""
    cmds = []
    parent_args = ["--parent", parent_id] if parent_id else []
    for arc in manifest.get("archives", []):
        cmds.append(["gdrive", "mutate", "upload", arc["path"], *parent_args])
    manifest_path = manifest.get("manifest_path")
    if manifest_path:
        cmds.append(["gdrive", "mutate", "upload", str(manifest_path), *parent_args])
    cmds.append(["gdrive", "mutate", "upload", str(notebook_path), *parent_args,
                 "--mime-type", "application/vnd.google.colaboratory"])
    return cmds


def main():
    parser = argparse.ArgumentParser(description="Stage 3B Drive packager (dry-run by default).")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--account", default=os.environ.get("AGY_ACCOUNT", DEFAULT_ACCOUNT))
    parser.add_argument("--parent-id", default=None)
    parser.add_argument("--execute", action="store_true", help="Actually invoke gdrive CLI.")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).expanduser().resolve()
    out_dir = assert_outside_repo(args.out_dir, repo_root, label="--out-dir", create=False)
    nb_path = repo_root / "benchmarks" / "colab_o1_vlm_benchmark.ipynb"
    manifest = pack_stage_archives(repo_root, Path(args.dataset_dir) if args.dataset_dir else None, out_dir)
    cmds = build_upload_commands(manifest, nb_path, args.parent_id)
    results = [run_gdrive_with_backoff(c, args.account, dry_run=not args.execute) for c in cmds]
    print(json.dumps({"dry_run": not args.execute, "manifest": manifest, "uploads": results}, indent=2))


if __name__ == "__main__":
    main()
