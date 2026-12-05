"""Pinned assets: model checkpoints and the ESCO v1.2.1 release.

    python -m screening.assets              # fetch ESCO from the ESCO API and the models, then check them
    python -m screening.assets --from DIR   # take ESCO files from DIR instead, still checked against the pins
    python -m screening.assets --check      # only check the files already present

Files live under SCREENING_DATA (default: services/screening/.data), which is not version controlled. Every ESCO
file is checked against its pinned SHA-256; models are pinned by revision.
"""
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SCREENING_DATA", ROOT / ".data"))
RAW = DATA / "raw"
UA = {"User-Agent": "careers-screening/0.1"}

ESCO_VERSION = "v1.2.1"
ESCO_API = "https://ec.europa.eu/esco/api"
ESCO_SHA256 = {
    "skills": "94a8c542e0a739b05f3ce9938737dcc0b92a97d1f7fe593e35d905b293967937",
    "occupations": "e224db28c11712e37b949034a91823134a7a5e1edd0191207eed88cfb52a666c",
    "groups": "67d7f37b73f972ef2af3366bf119396e6c7a3cd0b3b313ae98a97ce003c139d0",
}
ESCO_COUNTS = {"skills": 13939, "occupations": 3039, "groups": 556}
MODELS = {
    "skill_tagger": ("jjzha/jobbert_skill_extraction", "a6211b675e287f3a07ffd4834b8182a2b519589b"),
    "knowledge_tagger": ("jjzha/jobbert_knowledge_extraction", "9dea9759b7e290413cb4d92e8cae338affab9be4"),
    "linker": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
}
MODEL_SKIP = ["*.bin", "onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot", "tf_model*", "rust_model*",
              "flax*"]


class AssetError(RuntimeError):
    pass


def esco_path(name):
    return RAW / "esco" / ESCO_VERSION / f"{name}.jsonl"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_esco():
    """Raise AssetError unless every ESCO file is present and matches its pinned SHA-256."""
    for name, want in ESCO_SHA256.items():
        path = esco_path(name)
        if not path.exists():
            raise AssetError(f"missing {path}; run python -m screening.assets")
        got = sha256(path)
        if got != want:
            raise AssetError(f"{path.name} has SHA-256 {got}, expected {want}")


def _fetch(url, retries=5):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def _esco_json(endpoint, **params):
    query = urllib.parse.urlencode({"language": "en", "selectedVersion": ESCO_VERSION, **params}, doseq=True)
    time.sleep(0.2)  # stay well below any rate limit of the public API
    return json.loads(_fetch(f"{ESCO_API}/{endpoint}?{query}"))


def _links(concept, key):
    v = concept["_links"].get(key) or []
    return v if isinstance(v, list) else [v]


def _text(field):
    field = field or {}
    en = field.get("en")
    return en.get("literal", "") if isinstance(en, dict) else (en or "")


def _esco_concepts(kind, batch=50):
    """All concepts of one kind ('skill' or 'occupation') in the pinned version, with full records."""
    uris, total, page_no, size = [], None, 0, 500
    while total is None or page_no * size < total:
        page = _esco_json("search", type=kind, limit=size, offset=page_no)  # the API's offset is a page index
        total = page["total"]
        uris += [r["uri"] for r in page["_embedded"]["results"]]
        page_no += 1
    uris = sorted(set(uris))
    if len(uris) != total:
        raise AssetError(f"ESCO {kind}: listed {len(uris)} unique concepts, API reports {total}")
    cache = RAW / "esco" / ESCO_VERSION / "_cache" / kind
    cache.mkdir(parents=True, exist_ok=True)

    def fetch_batch(i):
        path = cache / f"{i:06d}.json"
        if not path.exists():
            path.write_text(json.dumps(_esco_json(f"resource/{kind}", uris=uris[i:i + batch])["_embedded"]))
        return json.loads(path.read_text())

    records = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for part in pool.map(fetch_batch, range(0, len(uris), batch)):
            records.update(part)
    missing = set(uris) - set(records)
    if missing:
        raise AssetError(f"ESCO {kind}: {len(missing)} concepts returned no record")
    return [records[u] for u in uris]


def _esco_groups(start):
    cache = RAW / "esco" / ESCO_VERSION / "_cache" / "group"
    cache.mkdir(parents=True, exist_ok=True)
    seen, todo, rows = set(), sorted(start), []
    while todo:
        uri = todo.pop()
        if uri in seen:
            continue
        seen.add(uri)
        path = cache / (hashlib.sha256(uri.encode()).hexdigest()[:24] + ".json")
        if not path.exists():
            path.write_text(json.dumps(_esco_json("resource/concept", uri=uri)))
        c = json.loads(path.read_text())
        broader = sorted(link["uri"] for k in ("broaderConcept", "broaderHierarchyConcept") for link in _links(c, k))
        rows.append({"uri": uri, "label": c.get("title", ""), "broader": broader})
        todo += [b for b in broader if b not in seen]
    return sorted(rows, key=lambda r: r["uri"])


def fetch_esco():
    """Build skills, occupations and groups from the ESCO API exactly as the screening study did."""
    skills = [{
        "uri": c["uri"],
        "preferred_label": c["preferredLabel"].get("en", c.get("title", "")),
        "alt_labels": sorted((c.get("alternativeLabel") or {}).get("en", []) or []),
        "hidden_labels": sorted((c.get("hiddenLabel") or {}).get("en", []) or []),
        "description": _text(c.get("description")),
        "skill_type": [link["title"] for link in _links(c, "hasSkillType")],
        "reuse_level": [link["uri"].rsplit("/", 1)[-1] for link in _links(c, "hasReuseLevel")],
        "broader": sorted(link["uri"] for link in _links(c, "broaderHierarchyConcept")),
        "broader_skills": sorted(link["uri"] for link in _links(c, "broaderSkill")),
        "narrower_skills": sorted(link["uri"] for link in _links(c, "narrowerSkill")),
        "essential_skills": sorted({link["uri"] for k in ("hasEssentialSkill", "isEssentialForSkill")
                                    for link in _links(c, k)}),
        "optional_skills": sorted({link["uri"] for k in ("hasOptionalSkill", "isOptionalForSkill")
                                   for link in _links(c, k)}),
        "essential_for_occupations": sorted(link["uri"] for link in _links(c, "isEssentialForOccupation")),
        "optional_for_occupations": sorted(link["uri"] for link in _links(c, "isOptionalForOccupation")),
    } for c in _esco_concepts("skill")]
    occupations = [{
        "uri": c["uri"],
        "preferred_label": c["preferredLabel"].get("en", c.get("title", "")),
        "alt_labels": sorted((c.get("alternativeLabel") or {}).get("en", []) or []),
        "description": _text(c.get("description")),
        "isco_group": [link["uri"].rsplit("/", 1)[-1] for link in _links(c, "broaderIscoGroup")],
        "essential_skills": sorted(link["uri"] for link in _links(c, "hasEssentialSkill")),
        "optional_skills": sorted(link["uri"] for link in _links(c, "hasOptionalSkill")),
    } for c in _esco_concepts("occupation")]
    groups = _esco_groups({g for r in skills for g in r["broader"]})
    for name, rows in [("skills", skills), ("occupations", occupations), ("groups", groups)]:
        path = esco_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows))


def copy_esco(src):
    for name in ESCO_SHA256:
        dest = esco_path(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(src) / f"{name}.jsonl", dest)


def fetch_models():
    from huggingface_hub import snapshot_download
    for repo, revision in MODELS.values():
        snapshot_download(repo, revision=revision, ignore_patterns=MODEL_SKIP)


def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame(json.loads(line) for line in f)


def esco_skills():
    """ESCO skills in the pinned release, with labels, description, type, reuse level and relations."""
    return _jsonl(esco_path("skills"))


def esco_occupations():
    return _jsonl(esco_path("occupations"))


def esco_groups():
    """Skill and knowledge groups above the skills, with their broader groups."""
    return _jsonl(esco_path("groups"))


def main(argv):
    if "--check" not in argv:
        if "--from" in argv:
            copy_esco(argv[argv.index("--from") + 1])
        else:
            fetch_esco()
        fetch_models()
    check_esco()
    print(f"ESCO {ESCO_VERSION} verified ({', '.join(f'{k} {v}' for k, v in ESCO_COUNTS.items())}); "
          f"models pinned at {', '.join(r[:8] for _, r in MODELS.values())}")


if __name__ == "__main__":
    main(sys.argv[1:])
