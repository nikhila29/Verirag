"""Seed the running backend with the bundled sample documents.

Usage: start the backend, then `python scripts_seed.py`.
"""
import pathlib
import sys

import requests

API_URL = "http://localhost:8000"

if __name__ == "__main__":
    docs_dir = pathlib.Path(__file__).parent / "sample_docs"
    for path in sorted(docs_dir.glob("*.md")):
        resp = requests.post(
            f"{API_URL}/documents/text",
            json={"name": path.name, "text": path.read_text()},
            timeout=30,
        )
        if resp.status_code == 201:
            doc = resp.json()
            print(f"indexed {doc['name']}: {doc['num_chunks']} chunks")
        else:
            print(f"FAILED {path.name}: {resp.status_code} {resp.text}", file=sys.stderr)
