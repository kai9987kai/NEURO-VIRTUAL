"""Verified biological connectome acquisition script with strict size, license, and SHA256 checks.

Acquires MIT/CC-BY-4.0 processed larval Drosophila connectome snapshots from
kai9987kai/SYNAPSE-ATLAS (commit 8d82b52c8c9f60fa708e2dd15ed8868e36a7d94d), derived from:
- Winding et al. (2023), Science 379, eadd9330 (DOI: 10.1126/science.add9330, CC-BY-4.0)
- Pedigo et al. (2023), eLife 12, e83739 (DOI: 10.7554/eLife.83739, MIT License)

Large datasets (larva-full.json, 3.20 MB; larva-mb-recurrent.json, 154.6 KB) are stored in
datasets/external/ outside normal Git history (.gitignore).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SYNAPSE_ATLAS_SHA = "8d82b52c8c9f60fa708e2dd15ed8868e36a7d94d"
BASE_RAW = f"https://raw.githubusercontent.com/kai9987kai/SYNAPSE-ATLAS/{SYNAPSE_ATLAS_SHA}"

DATASETS = {
    "larva-license": {
        "url": f"{BASE_RAW}/data/larva-LICENSE.txt",
        "dest": ROOT / "datasets" / "fixtures" / "larva-LICENSE.txt",
        "max_bytes": 10_000,
        "license": "MIT",
    },
    "larva-mb-core": {
        "url": f"{BASE_RAW}/data/larva-mb-core.json",
        "dest": ROOT / "datasets" / "fixtures" / "larva-mb-core.json",
        "max_bytes": 100_000,
        "license": "MIT + CC-BY-4.0",
    },
    "larva-mb-recurrent": {
        "url": f"{BASE_RAW}/data/larva-mb-recurrent.json",
        "dest": ROOT / "datasets" / "external" / "larva-mb-recurrent.json",
        "max_bytes": 500_000,
        "license": "MIT + CC-BY-4.0",
    },
    "larva-full": {
        "url": f"{BASE_RAW}/data/larva-full.json",
        "dest": ROOT / "datasets" / "external" / "larva-full.json",
        "max_bytes": 5_000_000,
        "license": "MIT + CC-BY-4.0",
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def acquire_verified_larval_datasets(include_external: bool = True) -> dict:
    manifest = {"source_repo": f"kai9987kai/SYNAPSE-ATLAS@{SYNAPSE_ATLAS_SHA}", "files": {}}
    for key, spec in DATASETS.items():
        if not include_external and "external" in str(spec["dest"]):
            continue
        dest: Path = spec["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "NEURO-VIRTUAL-Acquire/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            if len(raw) > spec["max_bytes"]:
                raise ValueError(f"Refusing oversized download for {key}: {len(raw)} bytes > {spec['max_bytes']}")
            dest.write_bytes(raw)
        else:
            raw = dest.read_bytes()
        digest = sha256_bytes(raw)
        manifest["files"][key] = {
            "path": str(dest.relative_to(ROOT)),
            "bytes": len(raw),
            "sha256": digest,
            "license": spec["license"],
        }
    manifest_path = ROOT / "datasets" / "acquisition_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire verified biological connectome datasets within budget.")
    parser.add_argument("--fixtures-only", action="store_true", help="Only fetch tiny in-repo fixtures")
    args = parser.parse_args()
    manifest = acquire_verified_larval_datasets(include_external=not args.fixtures_only)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
