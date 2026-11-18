"""What the CAD record decides for the contract and the package.

The record is `documents.json` (written by the runner from the trace of the CAD, in the contract's units and the
coordinates of the STEP file): `motions` ({name, type, with, axis, range, radius_m, frequency_hz, drive}) and `parts`
({part, mass_kg, material, bought, simplified, url}). From it, without anybody having to remember it:
- a motion that always moves `with` another: its joint follows the other's joint (`mimic`);
- a motion of type `orbit`: its joint is an orbit joint with the radius and the frequency of the record;
- the force (or torque) and the speed of a drive, where the joint gives none;
- the mass of a part: the record's own, else its volume at the density of the material the record names.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..jsonio import read_json, write_json
from .contract import MOVING, record_version

DOCUMENTS = "documents.json"
# kg/m^3 of common engineering materials, the first pattern found in the material's name (rounded handbook values)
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
ORDER = ("assumed", "calculated", "estimate", "source")  # how far a value can be trusted, weakest first


def _norm(text) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def _name(row: dict) -> str:
    return row.get("name") or f"{row.get('parent')}_{row.get('child')}"


def _plain(text) -> str:
    return str(text).replace("'", "")  # a check's name is quoted in the build's message


def density_of(material) -> float | None:
    text = str(material or "").lower()
    return next((rho for pattern, rho in DENSITIES if re.search(pattern, text)), None)


def read(contract_path: Path, documents_path: Path | str | None = None) -> dict:
    """The record that belongs to a contract: the file named, else documents.json next to the contract; {} without one."""
    path = Path(documents_path) if documents_path else Path(contract_path).with_name(DOCUMENTS)
    try:
        found = read_json(path)
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def motions(documents: dict) -> dict:
    return {m["name"]: m for m in (documents or {}).get("motions") or [] if isinstance(m, dict) and m.get("name")}


def joints_of(rows: list, named: dict) -> dict:
    """The joint row of each motion of the record: the one with the motion's name, else the first row not taken that
    names the motion in its document evidence."""
    rows = [r for r in rows or [] if isinstance(r, dict)]
    keys = {_norm(name): name for name in named}
    found = {keys[_norm(_name(r))]: r for r in rows if _norm(_name(r)) in keys}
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
    """The motion a motion moves with; when that one moves with another, the one that leads them all."""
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
    """The record says the two motions go over the same share of their ranges, each along its own axis:
    follower = k * leader + o with k = (follower range) / (leader range) and o = follower lower - k * leader lower
    (k = 1, o = 0 without ranges: a rotation without ends). A joint counts along its own axis; where that points
    against the axis of its motion in the record its value has the other sign, which turns the sign of k (and of o
    for the follower)."""
    ours, theirs = _pair(follow.get("range")), _pair(lead.get("range"))
    k = (ours[1] - ours[0]) / (theirs[1] - theirs[0]) if ours and theirs else 1.0
    o = ours[0] - k * theirs[0] if ours and theirs else 0.0
    s_lead, s_follow = _sign(lead_row, lead), _sign(follow_row, follow)
    return {"joint": _name(lead_row), "multiplier": round(s_follow * s_lead * k, 9), "offset": round(s_follow * o, 9) + 0.0}


def _cite(motion: dict, what: str) -> dict:
    drive = motion.get("drive") or {}
    page = next((e.get("url") for e in drive.get("evidence") or motion.get("evidence") or [] if isinstance(e, dict) and e.get("url")), None)
    return {"kind": "document", "ref": motion["name"], "text": what, "basis": drive.get("basis") if drive.get("basis") in ("source", "estimate") else "estimate",
            **({"url": page} if page else {})}


def apply(doc: dict, documents: dict) -> list[str]:
    """Write into the contract what the record decides and the contract does not say yet; what was written, in words.
    `mimic: false` on a joint (the person's word that it is not coupled) and values already given stay."""
    named, notes = motions(documents), []
    rows = joints_of(doc.get("joints"), named)
    for name, motion in named.items():
        row = rows.get(name)
        if row is None:
            continue
        first = leader_of(name, named)
        lead = rows.get(first)
        if lead is not None and lead is not row and row.get("mimic") is None and not isinstance(lead.get("mimic"), dict) \
                and row.get("type") in MOVING and lead.get("type") in MOVING:
            row["mimic"] = mimic_for(named[first], motion, lead, row)
            notes.append(f"{_name(row)} follows {_name(lead)} (x {row['mimic']['multiplier']:g}, + {row['mimic']['offset']:g})")
        radius, hz = motion.get("radius_m"), motion.get("frequency_hz")
        if motion.get("type") == "orbit" and row.get("type") == "fixed" and all(isinstance(v, (int, float)) and v > 0 for v in (radius, hz)):
            row.update(type="orbit", orbit={"radius_m": radius, "frequency_hz": hz}, axis=row.get("axis") or motion.get("axis") or [0, 0, 1])
            notes.append(f"{_name(row)} is an orbit of {radius * 1000:g} mm at {hz:g} Hz")
        drive = motion.get("drive") if isinstance(motion.get("drive"), dict) else {}
        limits = row.get("limits") if isinstance(row.get("limits"), dict) else {}
        new = {k: drive[k] for k in ("effort", "velocity") if limits.get(k) is None and isinstance(drive.get(k), (int, float)) and drive[k] > 0}
        if new and row.get("type") in (*MOVING, "orbit") and row.get("actuated") is not False and not isinstance(row.get("mimic"), dict):
            row["limits"] = {**limits, **new}
            said = ", ".join(f"{k} {v:g} {drive.get(k + '_unit') or ''}".strip() for k, v in new.items())
            row["evidence"] = [*(row.get("evidence") or []), _cite(motion, f"the drive of '{name}' in the CAD record: {said}")]
            notes.append(f"{_name(row)}: {said} from the drive of the record")
    return notes


def missing(doc: dict, documents: dict) -> list[str]:
    """Checks a package fails: a motion of the record that moves with another, or goes round an orbit, and that the
    joints of the contract do not carry."""
    named, out = motions(documents), []
    rows = joints_of(doc.get("joints"), named)
    for name, motion in named.items():
        row, lead = rows.get(name), leader_of(name, named)
        if lead and motion.get("type") in MOVING:
            if row is None or rows.get(lead) is None:
                out.append(_plain(f"coupling: {name} moves with {lead} in the CAD record, and "
                                  f"{name if row is None else lead} has no joint of its own"))
            elif row.get("mimic") is not False and (row.get("mimic") or {}).get("joint") != _name(rows[lead]):
                out.append(_plain(f"coupling: joint {_name(row)} must follow {_name(rows[lead])} (mimic)"))
        if motion.get("type") == "orbit" and (row is None or row.get("type") != "orbit"):
            out.append(_plain(f"orbit: {name} is an orbit in the CAD record and has no joint of type orbit"))
    return out


def apply_file(contract_path: Path, documents_path: Path | str | None = None) -> dict:
    """`apply` on the contract file; a change is written and recorded as a version of the tool's own."""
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
    """{part name: {mass_kg, material, bought, simplified, url}} of the record (`parts`, else the older `masses`)."""
    rows = (documents or {}).get("parts") or [{**m, "bought": m.get("from_data_sheet")} for m in (documents or {}).get("masses") or []]
    return {r["part"]: r for r in rows if isinstance(r, dict) and r.get("part")}


def leaf_density(fact: dict | None, volume: float | None, body_density: float | None, default: float | None,
                 fallback: float) -> tuple:
    """(density, mass or None, basis, words) for one part: the record's own mass (`source` when it is a bought part with
    its page, else `estimate`), the density the contract gives its body (`estimate`), its volume at the density of the
    material the record names (`calculated`), the contract's default density (`estimate`), else `fallback` (`assumed`)."""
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
    """The basis of a sum: the weakest one that carries at least a tenth of it."""
    total = sum(shares.values()) or 1.0
    return next((b for b in ORDER if shares.get(b, 0.0) >= 0.1 * total), max(shares, key=shares.get) if shares else "assumed")


def row_basis(evidence, refs: tuple) -> tuple | None:
    """How a value of a contract row is backed: (basis, words) from the evidence that names one of `refs`; the last
    word on it decides: a person's answer, a measurement, or a value filled in with no person there."""
    rows = [e for e in evidence or [] if isinstance(e, dict)]
    said = [e for e in rows if str(e.get("ref") or "").endswith(refs) and (e.get("kind") in ("interview", "measurement") or e.get("basis") == "assumed")]
    if said and said[-1].get("basis") == "assumed":
        return "assumed", "a value filled in without the person"
    if said:
        return "source", "the person's answer" if said[-1]["kind"] == "interview" else "a measurement"
    cited = [e for e in rows if e.get("kind") == "document"]
    if cited:
        best = next((e for e in cited if e.get("basis") == "source"), cited[0])
        return ("source" if best.get("basis") == "source" else "estimate"), f"the documents ({best.get('ref') or 'no reference'})"
    return None
