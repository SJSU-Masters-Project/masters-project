# Ported from the screening study's code (what-screening-cannot-read); logic, constants and prompts unchanged.
"""ESCO structure used by unstated-skill inference: reuse levels, the skill and group hierarchy, skill-to-skill
relations and occupation links.

A skill held by the candidate can support a required skill only through an ESCO relation, and how far that
relation may reach depends on how widely ESCO says the required skill applies (its reuse level). Each level
admits everything the narrower level admits:

    occupation-specific  parent, child, sibling, related
    sector-specific      + target occupation (both are essential or optional skills of the job's occupation)
    cross-sector         + shared grandparent (their groups share a broader group)
    transversal          any skill
"""
from collections import defaultdict

from screening.assets import esco_groups, esco_occupations, esco_skills

ORDER = ["parent", "child", "sibling", "related", "target_occupation", "shared_grandparent", "any"]
ALLOWED = {
    "occupation-specific": {"parent", "child", "sibling", "related"},
    "sector-specific": {"parent", "child", "sibling", "related", "target_occupation"},
    "cross-sector": {"parent", "child", "sibling", "related", "target_occupation", "shared_grandparent"},
    "transversal": set(ORDER),
}


class EscoGraph:
    def __init__(self):
        skills, groups, occupations = esco_skills(), esco_groups(), esco_occupations()
        self.label = dict(zip(skills.uri, skills.preferred_label))
        self.description = dict(zip(skills.uri, skills.description))
        self.level = {u: (lv[0] if len(lv) else "occupation-specific") for u, lv in zip(skills.uri, skills.reuse_level)}
        self.groups = {u: set(b) for u, b in zip(skills.uri, skills.broader)}
        group_parent = {g: set(b) for g, b in zip(groups.uri, groups.broader)}
        self.grandgroups = {u: {p for g in gs for p in group_parent.get(g, ())} for u, gs in self.groups.items()}
        self.parents = defaultdict(set)
        for u, b, n in zip(skills.uri, skills.broader_skills, skills.narrower_skills):
            self.parents[u] |= set(b)
            for child in n:
                self.parents[child].add(u)
        self.related = defaultdict(set)
        for u, e, o in zip(skills.uri, skills.essential_skills, skills.optional_skills):
            for v in [*e, *o]:
                self.related[u].add(v)
                self.related[v].add(u)
        self.occupation_skills = {o: set(e) | set(p) for o, e, p in
                                  zip(occupations.uri, occupations.essential_skills, occupations.optional_skills)}

    def relation(self, required, held, occupation=None):
        """The closest relation through which `held` bears on `required`, "any" when no named relation holds.
        "parent" means the held skill is broader than the required one."""
        if held in self.parents.get(required, ()):
            return "parent"
        if required in self.parents.get(held, ()):
            return "child"
        if (self.groups.get(required, set()) & self.groups.get(held, set())
                or self.parents.get(required, set()) & self.parents.get(held, set())):
            return "sibling"
        if held in self.related.get(required, ()):
            return "related"
        if occupation and {required, held} <= self.occupation_skills.get(occupation, set()):
            return "target_occupation"
        if self.grandgroups.get(required, set()) & self.grandgroups.get(held, set()):
            return "shared_grandparent"
        return "any"

    def licence(self, required, held, occupation=None):
        """The relation that licenses `held` as support for `required` under the reuse-level rule, or None."""
        rel = self.relation(required, held, occupation)
        return rel if rel in ALLOWED.get(self.level.get(required), ALLOWED["occupation-specific"]) else None
