"""Upload the sample workbook to a running API and wait until it is processed.

Usage: python -m scripts.load_sample_dataset [--api http://localhost:8000]
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

from scripts.download_dataset import RAW_DIR, WORKBOOK


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://localhost:8000")
    api = parser.parse_args().api.rstrip("/")

    path = RAW_DIR / WORKBOOK
    if not path.exists():
        print("Run 'python -m scripts.download_dataset' first.", file=sys.stderr)
        return 1
    try:
        with path.open("rb") as workbook:
            response = httpx.post(
                f"{api}/datasets/upload",
                files={"file": (path.name, workbook)},
                data={"name": "UCI Online Retail II"},
                timeout=300,
            )
        response.raise_for_status()
        dataset = response.json()
        print(f"Uploaded as {dataset['id']}. Processing about one million rows.")
        while dataset["status"] in ("queued", "running"):
            time.sleep(5)
            dataset = httpx.get(f"{api}/datasets/{dataset['id']}", timeout=60).json()
    except httpx.HTTPError as error:
        print(f"The API request failed: {error}", file=sys.stderr)
        return 1
    if dataset["status"] == "failed":
        print(f"Processing failed: {dataset['error_message']}", file=sys.stderr)
        return 1
    print(f"Ready: {dataset['row_count']:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
