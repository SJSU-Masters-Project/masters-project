"""Minimal in-memory MongoDB fake supporting lease expiry and fencing tokens."""

import copy
from types import SimpleNamespace


def _matches(doc: dict, query: dict) -> bool:
    for key, expected in query.items():
        actual = doc.get(key)
        if isinstance(expected, dict):
            if "$in" in expected:
                if actual not in expected["$in"]:
                    return False
            elif "$lte" in expected:
                if actual is None or actual > expected["$lte"]:
                    return False
            else:
                raise NotImplementedError(f"Unsupported operator: {expected}")
        elif actual != expected:
            return False
    return True


class FakeCollection:
    def __init__(self):
        self.docs: list[dict] = []

    def insert_one(self, doc: dict):
        self.docs.append(copy.deepcopy(doc))
        return SimpleNamespace(inserted_id=doc.get("_id"))

    def find_one(self, query: dict) -> dict | None:
        for doc in self.docs:
            if _matches(doc, query):
                return copy.deepcopy(doc)
        return None

    def find(self, query: dict | None = None) -> list[dict]:
        query = query or {}
        return [copy.deepcopy(doc) for doc in self.docs if _matches(doc, query)]

    def update_one(self, query: dict, update: dict):
        for doc in self.docs:
            if _matches(doc, query):
                for k, v in update.get("$set", {}).items():
                    doc[k] = copy.deepcopy(v)
                return SimpleNamespace(matched_count=1, modified_count=1)
        return SimpleNamespace(matched_count=0, modified_count=0)

    def update_many(self, query: dict, update: dict):
        count = 0
        for doc in self.docs:
            if _matches(doc, query):
                for k, v in update.get("$set", {}).items():
                    doc[k] = copy.deepcopy(v)
                count += 1
        return SimpleNamespace(matched_count=count, modified_count=count)

    def replace_one(self, query: dict, replacement: dict, upsert: bool = False):
        for idx, doc in enumerate(self.docs):
            if _matches(doc, query):
                self.docs[idx] = copy.deepcopy(replacement)
                return SimpleNamespace(matched_count=1, modified_count=1)
        if upsert:
            self.docs.append(copy.deepcopy(replacement))
            return SimpleNamespace(matched_count=0, modified_count=0, upserted_id=True)
        return SimpleNamespace(matched_count=0, modified_count=0)

    def find_one_and_update(
        self,
        query: dict,
        update: dict,
        sort: list[tuple[str, int]] | None = None,
        return_document=None,
    ) -> dict | None:
        matched = [doc for doc in self.docs if _matches(doc, query)]
        if not matched:
            return None
        if sort:
            for field, direction in reversed(sort):
                matched.sort(key=lambda d: d.get(field), reverse=(direction < 0))
        target = matched[0]
        for k, v in update.get("$set", {}).items():
            target[k] = copy.deepcopy(v)
        return copy.deepcopy(target)


class FakeScreeningDB:
    def __init__(self):
        self.screening_runs = FakeCollection()
        self.screening_runtime = FakeCollection()
        self.profiles = FakeCollection()
        self.resumes = FakeCollection()
        self.jobs = FakeCollection()
