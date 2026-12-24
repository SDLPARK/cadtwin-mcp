from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..jsonio import read_json, write_json
from .contract import MOVING, joint_name, record_version

DOCUMENTS = "documents.json"
DENSITIES = (
    (r"stainless|\ba[24]\b|1\.43|1\.44|\b30[34]\b|\b316", 7900.0), (r"steel|iron", 7850.0), (r"alumin", 2700.0),
    (r"brass", 8500.0), (r"bronze", 8800.0), (r"copper", 8960.0), (r"titan", 4500.0), (r"\bpom\b|acetal|delrin", 1410.0),
    (r"ptfe|teflon", 2200.0), (r"peek", 1310.0), (r"pmma|acryl", 1180.0), (r"polycarbonate|\bpc\b", 1200.0),
    (r"\bpa\s?\d*\b|nylon|polyamide", 1140.0), (r"\babs\b", 1050.0), (r"\bpla\b", 1240.0), (r"\bpetg?\b", 1270.0),
    (r"polypropylene|\bpp\b", 905.0), (r"polyethylene|\bhdpe\b|\bpe\b", 950.0), (r"\bpvc\b", 1400.0),
    (r"\bfkm\b|viton", 1850.0), (r"silicone", 1150.0), (r"\bpur?\b|polyurethane", 1200.0),
    (r"\bnbr\b|\bepdm\b|rubber", 1200.0), (r"borosilicate", 2230.0), (r"glass", 2500.0), (r"alumina|ceramic", 3900.0),
    (r"carbon fib|cfrp", 1600.0),
)
ORDER = ("assumed", "calculated", "estimate", "source")


def _norm(text) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def _plain(text) -> str:
    return str(text).replace("'", "")


def density_of(material) -> float | None:
    text = str(material or "").lower()
    return next((rho for pattern, rho in DENSITIES if re.search(pattern, text)), None)


def read(contract_path: Path, documents_path: Path | str | None = None) -> dict:
    path = Path(documents_path) if documents_path else Path(contract_path).with_name(DOCUMENTS)
    try:
        found = read_json(path)
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def motions(documents: dict) -> dict:
    return {m["name"]: m for m in (documents or {}).get("motions") or [] if isinstance(m, dict) and m.get("name")}


def joints_of(rows: list, named: dict) -> dict:
    rows = [r for r in rows or [] if isinstance(r, dict)]
    keys = {_norm(name): name for name in named}
    found = {keys[_norm(joint_name(r))]: r for r in rows if _norm(joint_name(r)) in keys}
    taken = {id(r) for r in found.values()}
    for row in rows:
        cited = [keys.get(_norm(e.get("ref"))) for e in row.get("evidence") or []
                 if isinstance(e, dict) and e.get("kind") == "document"]
        motion = next((m for m in cited if m), None)
        if id(row) not in taken and motion and motion not in found:
            found[motion] = row
            taken.add(id(row))
    return found


def leader_of(name: str, named: dict) -> str | None:
    seen, lead = {name}, named[name].get("with")
    while lead in named and lead not in seen and named[lead].get("with") in named:
        seen.add(lead)
        lead = named[lead]["with"]
    return lead if lead in named and lead not in seen else None


def _pair(value) -> list | None:
    ok = isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value)
    return value if ok and value[0] != value[1] else None


def _sign(row: dict, motion: dict) -> float:
    try:
        return -1.0 if float(np.dot(np.asarray(row["axis"], float), np.asarray(motion["axis"], float))) < 0 else 1.0
    except (KeyError, TypeError, ValueError):
        return 1.0


def mimic_for(lead: dict, follow: dict, lead_row: dict, follow_row: dict) -> dict:
    ours, theirs = _pair(follow.get("range")), _pair(lead.get("range"))
    k = (ours[1] - ours[0]) / (theirs[1] - theirs[0]) if ours and theirs else 1.0
    o = ours[0] - k * theirs[0] if ours and theirs else 0.0
    s_lead, s_follow = _sign(lead_row, lead), _sign(follow_row, follow)
    return {"joint": joint_name(lead_row), "multiplier": round(s_follow * s_lead * k, 9), "offset": round(s_follow * o, 9) + 0.0}


def same_kind(a: dict, b: dict) -> bool:
    return (a.get("type") == "prismatic") == (b.get("type") == "prismatic")


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def own_steps(doc: dict, lead: str, name: str, k: float, o: float, limits: dict) -> int:
    """A step of its own for each step of the leader: it starts with it and takes as long."""
    seq = doc.get("motions")
    steps = seq.get("steps") if isinstance(seq, dict) else None
    if not isinstance(steps, list):
        return 0
    has = {s.get("operation") for s in steps if isinstance(s, dict) and s.get("joint") == name}
    lo, hi = (limits.get(x) if _number(limits.get(x)) else None for x in ("lower", "upper"))
    i = added = 0
    while i < len(steps):
        s = steps[i]
        if isinstance(s, dict) and s.get("joint") == lead and _number(s.get("to")) and s.get("operation") not in has:
            to = k * s["to"] + o
            to = to if lo is None or hi is None else min(max(to, lo), hi)
            for t in steps[i + 1:]:
                if isinstance(t, dict) and _number(t.get("after")) and t["after"] > i:
                    t["after"] += 1
            steps.insert(i + 1, {"joint": name, "to": round(to, 9) + 0.0, **({"operation": s["operation"]} if s.get("operation") is not None else {}),
                                 **{x: s[x] for x in ("start_s", "after", "wait_s") if s.get(x) is not None}, **({"speed": round(abs(k) * s["speed"], 9)} if _number(s.get("speed")) and s["speed"] > 0 else {})})
            added += 1
            i += 1
        i += 1
    return added


def apart(doc: dict, lead_motion: dict, motion: dict, lead: dict, row: dict) -> list[str]:
    m = mimic_for(lead_motion, motion, lead, row)
    k, o, name, first, did = m["multiplier"], m["offset"], joint_name(row), joint_name(lead), []
    if isinstance(row.get("mimic"), dict):
        row.pop("mimic")
        did.append("no follower")
    if row.get("actuated") is None:
        row["actuated"] = True
        did.append("driven on its own")
    limits, theirs = row.get("limits") if isinstance(row.get("limits"), dict) else {}, lead.get("limits") if isinstance(lead.get("limits"), dict) else {}
    new = {**({"velocity": round(abs(k) * theirs["velocity"], 9)} if limits.get("velocity") is None and _number(theirs.get("velocity")) and theirs["velocity"] > 0 else {}),
           **({"effort": round(theirs["effort"] / abs(k), 6)} if limits.get("effort") is None and _number(theirs.get("effort")) and theirs["effort"] > 0 else {})}
    if new:
        row["limits"] = limits = {**limits, **new}
        did.append(", ".join(f"{key} {value:g}" for key, value in new.items()) + " from the drive of the leader")
    n = own_steps(doc, first, name, k, o, limits)
    if n:
        did.append(f"{n} steps of its own in the motion sequence")
    if not did:
        return []
    ours, lead_range = _pair(motion.get("range")), _pair(lead_motion.get("range"))
    ratio = (f" ({abs(ours[1] - ours[0]):g} {'m' if row.get('type') == 'prismatic' else 'rad'} for {abs(lead_range[1] - lead_range[0]):g} "
             f"{'m' if lead.get('type') == 'prismatic' else 'rad'})") if ours and lead_range else ""
    row["evidence"] = [*(row.get("evidence") or []), _cite(motion, _plain(
        f"Moves with '{lead_motion['name']}' in the CAD record{ratio}. The model couples only joints of one kind (a slide to a slide, a rotation "
        f"to a rotation), so this joint does not follow: it is driven on its own ({'; '.join(did)}). Its drive stands in for the linkage."))]
    return [f"{name} moves with {first} in the record and is not of its kind: {'; '.join(did)}"]


def _cite(motion: dict, what: str) -> dict:
    drive = motion.get("drive") or {}
    page = next((e.get("url") for e in drive.get("evidence") or motion.get("evidence") or [] if isinstance(e, dict) and e.get("url")), None)
    return {"kind": "document", "ref": motion["name"], "text": what, "basis": drive.get("basis") if drive.get("basis") in ("source", "estimate") else "estimate",
            **({"url": page} if page else {})}


def riding(doc: dict, documents: dict) -> list[str]:
    """What is fastened to an item and travels with it: a body of its own on a fixed joint, without a collision shape, that later stages move with the item."""
    notes, bodies = [], {b.get("name") for b in doc.get("bodies") or []}
    for seat, parts in (documents.get("goes_with") or {}).items():
        name = "with_" + re.sub(r"\W", "_", seat)
        if name in bodies or not doc.get("default_body"):
            continue
        why = [{"kind": "document", "ref": seat, "basis": "estimate", "text": f"fastened to the item that starts at seat {seat} and travels with it"}]
        select = [{"name": part} for part in parts]
        doc["bodies"].append({"name": name, "select": select, "status": "inferred", "evidence": why})
        doc.setdefault("joints", []).append({"name": name, "type": "fixed", "parent": doc["default_body"], "child": name, "status": "inferred", "evidence": why})
        rules = doc.setdefault("collision", {})
        rules["omit_select"] = [*(rules.get("omit_select") or []), *select]
        notes.append(f"{name}: {len(parts)} parts that travel with the item of seat {seat}")
    return notes


def apply(doc: dict, documents: dict) -> list[str]:
    named, notes = motions(documents), riding(doc, documents)
    rows = joints_of(doc.get("joints"), named)
    for name, motion in named.items():
        row = rows.get(name)
        if row is None:
            continue
        first = leader_of(name, named)
        lead = rows.get(first)
        coupled = lead is not None and lead is not row and not isinstance(lead.get("mimic"), dict) and row.get("type") in MOVING and lead.get("type") in MOVING
        if coupled and not same_kind(row, lead):
            if row.get("mimic") is not False:
                notes += apart(doc, named[first], motion, lead, row)
        elif coupled and row.get("mimic") is None:
            row["mimic"] = mimic_for(named[first], motion, lead, row)
            notes.append(f"{joint_name(row)} follows {joint_name(lead)} (x {row['mimic']['multiplier']:g}, + {row['mimic']['offset']:g})")
        radius, hz = motion.get("radius_m"), motion.get("frequency_hz")
        if motion.get("type") == "orbit" and row.get("type") == "fixed" and all(isinstance(v, (int, float)) and v > 0 for v in (radius, hz)):
            row.update(type="orbit", orbit={"radius_m": radius, "frequency_hz": hz}, axis=row.get("axis") or motion.get("axis") or [0, 0, 1])
            notes.append(f"{joint_name(row)} is an orbit of {radius * 1000:g} mm at {hz:g} Hz")
        drive = motion.get("drive") if isinstance(motion.get("drive"), dict) else {}
        limits = row.get("limits") if isinstance(row.get("limits"), dict) else {}
        new = {k: drive[k] for k in ("effort", "velocity") if limits.get(k) is None and isinstance(drive.get(k), (int, float)) and drive[k] > 0}
        if new and row.get("type") in (*MOVING, "orbit") and row.get("actuated") is not False and not isinstance(row.get("mimic"), dict):
            row["limits"] = {**limits, **new}
            said = ", ".join(f"{k} {v:g} {drive.get(k + '_unit') or ''}".strip() for k, v in new.items())
            row["evidence"] = [*(row.get("evidence") or []), _cite(motion, f"the drive of '{name}' in the CAD record: {said}")]
            notes.append(f"{joint_name(row)}: {said} from the drive of the record")
    return notes


def missing(doc: dict, documents: dict) -> list[str]:
    named, out = motions(documents), []
    rows = joints_of(doc.get("joints"), named)
    steps = [s for s in ((doc.get("motions") or {}).get("steps") if isinstance(doc.get("motions"), dict) else None) or [] if isinstance(s, dict)]
    for name, motion in named.items():
        row, lead = rows.get(name), leader_of(name, named)
        if lead and motion.get("type") in MOVING:
            if row is None or rows.get(lead) is None:
                out.append(_plain(f"coupling: {name} moves with {lead} in the CAD record, and "
                                  f"{name if row is None else lead} has no joint of its own"))
            elif row.get("type") in MOVING and rows[lead].get("type") in MOVING and not same_kind(row, rows[lead]):
                mine, theirs = ({s.get("operation") for s in steps if s.get("joint") == joint_name(r)} for r in (row, rows[lead]))
                if row.get("mimic") is not False and theirs - mine:
                    out.append(_plain(f"sequence: joint {joint_name(row)} moves with {joint_name(rows[lead])} in the CAD record and cannot follow it "
                                      f"in the model (a slide and a rotation): give it a step of its own that starts with each step of {joint_name(rows[lead])}"))
            elif row.get("mimic") is not False and (row.get("mimic") or {}).get("joint") != joint_name(rows[lead]):
                out.append(_plain(f"coupling: joint {joint_name(row)} must follow {joint_name(rows[lead])} (mimic)"))
        if motion.get("type") == "orbit" and (row is None or row.get("type") != "orbit"):
            out.append(_plain(f"orbit: {name} is an orbit in the CAD record and has no joint of type orbit"))
    return out


def apply_file(contract_path: Path, documents_path: Path | str | None = None) -> dict:
    contract_path = Path(contract_path)
    documents = read(contract_path, documents_path)
    if not documents:
        return {"changed": [], "missing": []}
    doc = read_json(contract_path)
    notes = apply(doc, documents)
    if notes:
        write_json(contract_path, doc)
        record_version(contract_path, "agent", "the tool, from the CAD record: " + "; ".join(notes))
    return {"changed": notes, "missing": missing(doc, documents)}


def part_facts(documents: dict) -> dict:
    rows = (documents or {}).get("parts") or []
    return {r["part"]: r for r in rows if isinstance(r, dict) and r.get("part")}


def leaf_density(fact: dict | None, volume: float | None, body_density: float | None, default: float | None,
                 fallback: float) -> tuple:
    fact = fact or {}
    mass = fact.get("mass_kg") if isinstance(fact.get("mass_kg"), (int, float)) and fact["mass_kg"] > 0 else None
    if mass:
        basis = "source" if fact.get("bought") and fact.get("url") else "estimate"
        return (mass / volume if volume else None), mass, basis, "the mass the CAD record gives" + (" from the part's page" if basis == "source" else "")
    if body_density:
        return body_density, None, "estimate", f"volume at the body's density {body_density:g} kg/m^3"
    rho = density_of(fact.get("material"))
    if rho and not fact.get("simplified"):
        return rho, None, "calculated", f"volume x density of the material the CAD record names ({rho:g} kg/m^3)"
    if default:
        return default, None, "estimate", f"volume at the default density of the contract {default:g} kg/m^3"
    return fallback, None, "assumed", f"volume at {fallback:g} kg/m^3, a density nobody gave" + (
        " (a simplified solid of a bought part)" if fact.get("simplified") else "")


def weakest(shares: dict) -> str:
    total = sum(shares.values()) or 1.0
    return next((b for b in ORDER if shares.get(b, 0.0) >= 0.1 * total), max(shares, key=shares.get) if shares else "assumed")


def row_source(evidence, refs: tuple) -> tuple | None:
    rows = [e for e in evidence or [] if isinstance(e, dict)]
    said = [e for e in rows if str(e.get("ref") or "").endswith(refs) and (e.get("kind") in ("interview", "measurement") or e.get("basis") == "assumed")]
    if said and said[-1].get("basis") == "assumed":
        return "assumed", "assumption", "a value filled in without the person"
    if said:
        return "source", said[-1]["kind"], "the person's answer" if said[-1]["kind"] == "interview" else "a measurement"
    cited = [e for e in rows if e.get("kind") == "document"]
    if cited:
        best = next((e for e in cited if e.get("basis") == "source"), cited[0])
        return ("source" if best.get("basis") == "source" else "estimate"), "document", f"the documents ({best.get('ref') or 'no reference'})"
    return None
