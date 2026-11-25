from __future__ import annotations

from . import couple

STATUSES = ("confirmed", "inferred", "assumed", "unknown")
STATUS_OF = {"source": "confirmed", "estimate": "inferred", "calculated": "inferred", "assumed": "assumed"}
DRIVE_KEYS = ("effort", "velocity", "acceleration")
REFS = {"lower": (".limits",), "upper": (".limits",), "home": (".home",), "actuated": (".actuated",)}
CAD_POSE = "the CAD pose: nothing gives the rest position"
NOT_SAID = "nothing says whether it is driven or moved by hand, gravity or contact"


def mark(value, status: str, source: str | None, basis: str, given=None) -> dict:
    out = {"value": value, "status": status, "source": source, "basis": basis}
    return out if given is None or given == value else {**out, "given": given}


def assumed(value, basis: str) -> dict:
    return mark(value, "assumed", "assumption", basis)


def given(value, evidence, refs: tuple) -> dict:
    found = couple.row_source(evidence, refs) or ("estimate", "contract", "the contract, no source named")
    return mark(value, STATUS_OF[found[0]], found[1], found[2])


def joint_values(entry: dict, drive: dict | None, ranged: dict | None) -> dict:
    if entry["type"] == "fixed":
        return {}
    limits, evidence, out = entry["limits"], entry["evidence"], {}
    if entry.get("orbit"):
        how = f"from the radius of the orbit, with room (orbit of {entry['orbit']['radius_m'] * 1000:g} mm)"
        for key in ("lower", "upper", "home"):
            out[key] = mark(entry["home"] if key == "home" else limits.get(key), "inferred", "calculation", how)
        out["actuated"] = mark(entry["actuated"], "inferred", "contract", "an orbit is driven")
    else:
        for key in ("lower", "upper") if entry["type"] != "continuous" else ():
            out[key] = assumed(*ranged[key]) if key in (ranged or {}) else given(limits.get(key), evidence, REFS[key])
        out["home"] = assumed(0.0, CAD_POSE) if entry["home"] is None else given(entry["home"], evidence, REFS["home"])
        out["actuated"] = mark(None, "unknown", None, NOT_SAID) if entry["actuated"] is None \
            else given(entry["actuated"], evidence, REFS["actuated"])
    for key in DRIVE_KEYS:
        row = (drive or {}).get(key)
        if row is not None:
            out[key] = mark(row["used"], STATUS_OF[row["basis"]], row["source"], row["from"], row["value"])
    return out


def follow(mine: dict, theirs: dict, leader: str) -> dict:
    out = dict(mine)
    for key in ("lower", "upper", "home"):
        if key in theirs and (mine.get(key) or {}).get("source") in ("assumption", "contract"):
            out[key] = {**theirs[key], "value": mine[key]["value"],
                        "basis": f"follows {leader}: {theirs[key]['basis']}"}
    return out


def body_values(mass: dict) -> dict:
    return {"mass_kg": mark(mass["mass_kg"], STATUS_OF[mass["basis"]], mass["source"], mass["from"])}
