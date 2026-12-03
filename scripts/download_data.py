"""Download the UCI dataset, convert it to CSV and verify it.

Needs internet access to archive.ics.uci.edu. If the CSV already exists and matches the expected
checksum, nothing is downloaded.
"""

from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from credit import config, data  # noqa: E402
from prepare_data import convert  # noqa: E402


def main() -> None:
    if config.DATA_RAW.exists() and data.sha256_of(config.DATA_RAW) == config.DATASET_CSV_SHA256:
        print("Dataset already present and verified.")
        return
    print(f"Downloading {config.DATASET_URL}")
    with urllib.request.urlopen(config.DATASET_URL, timeout=60) as response:  # noqa: S310
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    name = next(n for n in archive.namelist() if n.lower().endswith((".xls", ".xlsx")))
    tmp = ROOT / "data" / "raw" / name
    tmp.write_bytes(archive.read(name))
    try:
        convert(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    if data.sha256_of(config.DATA_RAW) != config.DATASET_CSV_SHA256:
        print("Warning: the CSV differs from the version used for the reported results.")


if __name__ == "__main__":
    main()
