"""Minimal Hugging Face Hub downloader using only the standard library.

    from zengine.hub import snapshot_download
    path = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", "models/qwen05")

Set ``HF_TOKEN`` for gated or private repositories. Files that already exist
with the expected size are skipped, so interrupted downloads resume cleanly.
"""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
DEFAULT_PATTERNS = ("*.json", "*.safetensors", "*.txt", "*.model")


def _request(url: str) -> urllib.request.Request:
    headers = {"User-Agent": "zengine-hub/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def list_files(repo_id: str, revision: str = "main") -> list[dict]:
    """``[{"path", "size"}]`` for every file in a model repo."""
    url = f"{HF_ENDPOINT}/api/models/{repo_id}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
    with urllib.request.urlopen(_request(url), timeout=60) as r:
        entries = json.load(r)
    return [{"path": e["path"], "size": e.get("lfs", {}).get("size", e.get("size"))}
            for e in entries if e.get("type") == "file"]


def resolve_url(repo_id: str, filename: str, revision: str = "main") -> str:
    return f"{HF_ENDPOINT}/{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(filename)}"


def download_file(url: str, dest: Path, expected_size: int | None = None) -> Path:
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(_request(url), timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=8 << 20)
    if expected_size is not None and tmp.stat().st_size != expected_size:
        raise IOError(f"size mismatch for {dest.name}: {tmp.stat().st_size} != {expected_size}")
    tmp.replace(dest)
    return dest


def snapshot_download(
    repo_id: str,
    local_dir: str | Path,
    allow_patterns: tuple[str, ...] = DEFAULT_PATTERNS,
    revision: str = "main",
) -> Path:
    """Download matching files of ``repo_id`` into ``local_dir``."""
    local_dir = Path(local_dir)
    files = [f for f in list_files(repo_id, revision) if any(fnmatch.fnmatch(f["path"], p) for p in allow_patterns)]
    if not files:
        raise FileNotFoundError(f"no files in {repo_id} match {allow_patterns}")
    for f in files:
        download_file(resolve_url(repo_id, f["path"], revision), local_dir / f["path"], f["size"])
    return local_dir
