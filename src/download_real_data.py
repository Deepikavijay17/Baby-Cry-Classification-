"""Download real baby cry .wav samples from the open-source Donate-a-Cry corpus.

Replaces synthetic files in `data/raw/` with real infant cry recordings across
5 classes (`hunger`, `belly_pain`, `discomfort`, `tiredness`, `burping`).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import urllib.parse
import urllib.request

REPO = "gveres/donateacry-corpus"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/master/"

CLASS_MAP = {
    "hungry": ("hunger", 24),
    "belly_pain": ("belly_pain", 16),
    "discomfort": ("discomfort", 24),
    "tired": ("tiredness", 24),
    "burping": ("burping", 8),
}


def download_donateacry(output_root: Path | str = "data/raw") -> int:
    """Fetch real baby cry .wav files from GitHub into `output_root`."""
    root = Path(output_root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(TREE_URL, headers={"User-Agent": "python"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        tree = json.loads(resp.read()).get("tree", [])

    by_src_class: dict[str, list[str]] = {k: [] for k in CLASS_MAP}
    for item in tree:
        path = item.get("path", "")
        if path.lower().endswith(".wav") and path.startswith("donateacry_corpus_cleaned_and_updated_data/"):
            parts = path.split("/")
            if len(parts) >= 3 and parts[1] in by_src_class:
                by_src_class[parts[1]].append(path)

    total = 0
    for src_cls, (dst_cls, limit) in CLASS_MAP.items():
        dst_dir = root / dst_cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        paths = sorted(by_src_class[src_cls])[:limit]
        for idx, rel_path in enumerate(paths, start=1):
            encoded_path = urllib.parse.quote(rel_path)
            url = RAW_BASE + encoded_path
            out_file = dst_dir / f"{dst_cls}_{idx:02d}.wav"
            urllib.request.urlretrieve(url, out_file)
            total += 1
        print(f"Downloaded {len(paths)} real baby cry files -> {dst_dir}")

    return total


if __name__ == "__main__":
    n = download_donateacry()
    print(f"Total real baby cry .wav files downloaded: {n}")
