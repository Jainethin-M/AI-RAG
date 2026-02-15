from __future__ import annotations

import argparse
import sys

import requests


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="http://localhost:8000", help="Backend base URL")
    p.add_argument("--path", required=True, help="Folder path to ingest (on backend machine)")
    args = p.parse_args()

    url = args.backend.rstrip("/") + "/ingest/folder"
    resp = requests.post(url, json={"path": args.path}, timeout=600)
    if resp.status_code >= 400:
        print(resp.text, file=sys.stderr)
        sys.exit(1)
    print(resp.json())


if __name__ == "__main__":
    main()
