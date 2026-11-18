"""Resolve part identifiers to leaf occurrences of an inventory."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from fnmatch import fnmatchcase

import numpy as np

NAME_FIELDS = ("name", "product_name", "instance_name")
CENTER_TOLERANCE_M = 0.0005
_ORDINAL = re.compile(r"^(.*)#(\d+)$")


class Match:
    def __init__(self, leaves: set[str], method: str, error: str | None = None):
        self.leaves, self.method, self.error = leaves, method, error


def _name(occurrence: dict, field: str) -> str:
    return (occurrence.get(field) or "").strip()


class Index:
    def __init__(self, inventory: dict):
        self.occurrences = {o["occurrence_id"]: o for o in inventory["occurrences"]}
        self.children: dict[str | None, list[str]] = defaultdict(list)
        for occurrence in inventory["occurrences"]:
            self.children[occurrence["parent_id"]].append(occurrence["occurrence_id"])
        self.ordinal: dict[tuple[str, str], int] = {}
        for siblings in self.children.values():
            for field in NAME_FIELDS:
                seen: dict[str, int] = defaultdict(int)
                for occurrence_id in siblings:
                    value = _name(self.occurrences[occurrence_id], field)
                    if value:
                        seen[value] += 1
                        self.ordinal[(occurrence_id, field)] = seen[value]
        self.leaves = [o["occurrence_id"] for o in inventory["occurrences"] if not o["is_assembly"]]
        self.splits = {row["name"]: row for row in inventory.get("splits") or []}
        self._below: dict[str, frozenset] = {}
        self.centers = {leaf: (np.asarray(box["min"]) + np.asarray(box["max"])) / 2 for leaf in self.leaves
                        if (box := self.occurrences[leaf]["bbox_world_m"]) is not None}

    def leaves_below(self, occurrence_id: str) -> frozenset:
        if occurrence_id not in self._below:
            if not self.occurrences[occurrence_id]["is_assembly"]:
                self._below[occurrence_id] = frozenset([occurrence_id])
            else:
                self._below[occurrence_id] = frozenset().union(
                    *(self.leaves_below(child) for child in self.children[occurrence_id]))
        return self._below[occurrence_id]

    def _segment_matches(self, occurrence_id: str, segment: str) -> bool:
        ordinal = _ORDINAL.match(segment)
        name, k = (ordinal.group(1).strip(), int(ordinal.group(2))) if ordinal else (segment, None)
        wildcard = "*" in name or "?" in name
        for field in NAME_FIELDS:
            value = _name(self.occurrences[occurrence_id], field)
            if value and (fnmatchcase(value, name) if wildcard else value == name) \
                    and (k is None or self.ordinal.get((occurrence_id, field)) == k):
                return True
        return False

    def match_path(self, path: str) -> Match:
        segments = [s.strip() for s in path.split("/") if s.strip()]
        if not segments:
            return Match(set(), "path", "empty identifier")
        found: set[str] = set()
        for occurrence_id in self.occurrences:
            node = occurrence_id
            for segment in reversed(segments):
                if node is None or not self._segment_matches(node, segment):
                    break
                node = self.occurrences[node]["parent_id"]
            else:
                found |= self.leaves_below(occurrence_id)
        ordinal = any(_ORDINAL.match(s) for s in segments)
        if found:
            return Match(found, "path_k" if ordinal else "path")
        if ordinal and self.match_path("/".join(_ORDINAL.sub(r"\1", s) for s in segments)).leaves:
            return Match(set(), "path_k", "ordinal out of range")
        return Match(set(), "path", "no occurrence with this name path")

    def match_center(self, point_m, tolerance_m: float = CENTER_TOLERANCE_M) -> Match:
        point = np.asarray(point_m, float)
        near = [leaf for leaf, c in self.centers.items() if np.linalg.norm(c - point) <= tolerance_m]
        if len(near) == 1:
            return Match(set(near), "center")
        return Match(set(), "center", "no leaf centre within tolerance" if not near else
                     f"{len(near)} leaf centres within tolerance (ambiguous)")

    def match(self, identifier, length_to_m: float = 1.0, tolerance_m: float = CENTER_TOLERANCE_M) -> Match:
        if isinstance(identifier, dict):
            if "id" in identifier:
                identifier = identifier["id"]
            elif "center_m" in identifier:
                return self.match_center(identifier["center_m"], identifier.get("tolerance_m", tolerance_m))
            elif "path" in identifier:
                identifier = identifier["path"]
            elif "name" in identifier:
                identifier = identifier["name"].replace("/", "?")
            else:
                return Match(set(), "unknown", f"selector needs id, path, name or center_m: {identifier}")
        identifier = str(identifier).strip()
        if identifier.startswith("occ:"):
            if identifier not in self.occurrences:
                return Match(set(), "id", "unknown occurrence id")
            return Match(set(self.leaves_below(identifier)), "id")
        if identifier.startswith("@center:"):
            try:
                point = np.asarray(json.loads(identifier[len("@center:"):]), float) * length_to_m
                assert point.shape == (3,)
            except (ValueError, AssertionError):
                return Match(set(), "center", "malformed @center")
            return self.match_center(point, tolerance_m)
        return self.match_path(identifier)


def identifier_for(index: Index, leaf: str) -> str:
    parts = []
    node = leaf
    while node is not None:
        occurrence = index.occurrences[node]
        name = _name(occurrence, "name")
        if not name or any(c in name for c in "/*?") or _ORDINAL.match(name):
            return leaf
        siblings = index.children[occurrence["parent_id"]]
        same = sum(_name(index.occurrences[s], "name") == name for s in siblings)
        parts.append(name + (f"#{index.ordinal[(node, 'name')]}" if same > 1 else ""))
        node = occurrence["parent_id"]
    return "/".join(reversed(parts))
