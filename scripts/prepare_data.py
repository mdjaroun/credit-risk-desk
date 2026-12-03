"""Convert the original UCI Excel file to the CSV used by the project and verify it.

Usage:  python scripts/prepare_data.py path/to/default_of_credit_card_clients.xls
The UCI download (scripts/download_data.py) calls this automatically.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit import config  # noqa: E402


def convert(xls_path: Path, out_path: Path = config.DATA_RAW) -> str:
    df = pd.read_excel(xls_path, header=1)
    if df.shape != (config.EXPECTED_ROWS, 25):
        raise SystemExit(f"Unexpected shape {df.shape}; expected ({config.EXPECTED_ROWS}, 25).")
    defaults = int(df.iloc[:, -1].sum())
    if defaults != config.EXPECTED_DEFAULTS:
        raise SystemExit(f"Unexpected default count {defaults}; expected {config.EXPECTED_DEFAULTS}.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote {out_path} ({len(df)} rows, {defaults} defaults = {defaults / len(df):.2%}).")
    print(f"SHA-256 of the CSV: {digest}")
    return digest


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    convert(Path(sys.argv[1]))
