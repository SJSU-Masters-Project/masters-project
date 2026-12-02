"""Check that the ported modules match the screening study's code in everything but imports and docstrings.

    python tools/check_port.py <path to the study repository>

Whole modules are compared as syntax trees with imports and docstrings removed; for `screening.pipeline`, which
gathers functions and constants from several study modules, each one is compared with its origin. Prints one line
per check and exits non-zero on any difference.
"""
import ast
import sys
from pathlib import Path

PORT = Path(__file__).resolve().parents[1] / "screening"
WHOLE = ["extract", "link", "esco_graph", "mechanisms", "score", "llm"]
PIECES = {  # name in screening/pipeline.py -> (study module, name there)
    "documents": ("base", "documents"), "linked_rows": ("base", "linked_rows"),
    "job_requirements": ("base", "job_requirements"), "profile_evidence": ("base", "profile_evidence"),
    "contains": ("configurations", "contains"), "evidence_sets": ("configurations", "evidence_sets"),
    "check_nesting": ("configurations", "check_nesting"), "context_of": ("configurations", "context_of"),
    "OCCUPATION_THRESHOLD": ("configurations", "OCCUPATION_THRESHOLD"),
    "PASSAGE_CANDIDATES": ("configurations", "PASSAGE_CANDIDATES"),
    "STOP": ("knowledge", "STOP"), "MAX_WORDS": ("knowledge", "MAX_WORDS"),
}


def strip(node):
    """The tree without imports and docstrings."""
    for parent in ast.walk(node):
        body = getattr(parent, "body", None)
        if isinstance(body, list):
            parent.body = [n for n in body if not isinstance(n, (ast.Import, ast.ImportFrom))
                           and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                    and isinstance(n.value.value, str))] or [ast.Pass()]
    return node


def parse(path):
    return strip(ast.parse(Path(path).read_text(encoding="utf-8")))


def named(tree):
    out = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = n
    return out


def main(study):
    src = Path(study) / "src" / "wscr"
    failures = 0
    for m in WHOLE:
        same = ast.dump(parse(src / f"{m}.py")) == ast.dump(parse(PORT / f"{m}.py"))
        print(f"{'same' if same else 'DIFFERENT'}  screening/{m}.py  vs  wscr/{m}.py")
        failures += not same
    port = named(parse(PORT / "pipeline.py"))
    origins = {m: named(parse(src / f"{m}.py")) for m in {m for m, _ in PIECES.values()}}
    for name, (m, there) in PIECES.items():
        same = name in port and ast.dump(port[name]) == ast.dump(origins[m][there])
        print(f"{'same' if same else 'DIFFERENT'}  pipeline.{name}  vs  wscr/{m}.{there}")
        failures += not same
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main(sys.argv[1])
