"""Load the development Wikipedia snapshot (screening.knowledge.dev) into the local knowledge database.

    SCREENING_ENV=local uv run python tools/dev_knowledge.py
"""
import json

from screening.knowledge.dev import load_dev
from screening.settings import knowledge_database

if __name__ == "__main__":
    m = load_dev(knowledge_database())
    print(json.dumps({k: m[k] for k in ("collection", "count", "content_sha256", "index_sha256")}, indent=2))
