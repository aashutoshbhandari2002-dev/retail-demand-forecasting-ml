"""Download the UCI Online Retail II workbook into data/raw.

Usage: python -m scripts.download_dataset

Source: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D (CC BY 4.0)
"""

from __future__ import annotations

import hashlib
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
# SHA-256 of the archive this project was developed against.
EXPECTED_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
WORKBOOK = "online_retail_II.xlsx"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    target = RAW_DIR / WORKBOOK
    if target.exists():
        print(f"Already present: {target}")
        return 0

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / "online_retail_ii.zip"
    try:
        print(f"Downloading {URL} (about 45 MB)")
        with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as output:
            while chunk := response.read(1 << 20):
                output.write(chunk)
        if sha256(archive) != EXPECTED_SHA256:
            print("Warning: the checksum differs from the version this project was built with.")
        with zipfile.ZipFile(archive) as contents:
            contents.extract(WORKBOOK, RAW_DIR)
    except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, KeyError) as error:
        print(f"Automatic download failed: {error}", file=sys.stderr)
        print(
            "Download it in a browser from "
            "https://archive.ics.uci.edu/dataset/502/online+retail+ii\n"
            f"then unzip it and save the workbook as {target}",
            file=sys.stderr,
        )
        return 1
    finally:
        archive.unlink(missing_ok=True)
    print(f"Saved {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
