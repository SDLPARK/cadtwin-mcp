# rigid_grouping.v1 — a neutral, hand-writable rigid-body grouping

A small JSON format that says which parts of one STEP file form each rigid body and how the bodies are
jointed. It is simple enough to write by hand or from a script, so results produced with or without the
cadtwin tools can be scored the same way (`cadtwin-eval score`). Every cadtwin package also contains one
(`grouping.json`).

## Example

```json
{
  "schema": "rigid_grouping.v1",
  "step_file": "hinged_box.step",
  "length_unit": "mm",
  "bodies": [
    {"name": "base",   "parts": ["HINGED_BOX/BASE_PLATE", "ISO 4762 M3x8"]},
    {"name": "lid",    "parts": ["HINGED_BOX/LID_ASSY"]},
    {"name": "sample", "parts": ["SAMPLE"], "detachable": true}
  ],
  "excluded": [],
  "joints": [
    {"name": "lid_hinge", "type": "revolute", "parent": "base", "child": "lid",
     "axis": [1, 0, 0], "origin": [0, 80, 25]}
  ]
}
```

## Coordinates

1. Positions are in the global frame of the STEP file (the frame of the top-level assembly), in
   `length_unit` (`"mm"` or `"m"`). This holds for the `grouping.json` of a package too, although the
   package's URDF, meshes, `scene.json` and `report.json` are turned so that the contract's `up_axis` is +Z
   (`report.json` and `scene.json` record the rotation under `up_axis`).
2. `axis` is a direction; its length and sign do not matter.
3. `origin` is any point on the axis of a `revolute` or `continuous` joint. It may be omitted for
   `prismatic` joints.

## Bodies and joints

1. `type` is one of `revolute`, `continuous`, `prismatic`, `fixed`; `parent` and `child` are body names.
2. A body without a joint is fixed in place, unless `"detachable": true` (a free object).
3. A leaf part belongs to at most one body. Parts mentioned nowhere are *unassigned*; when scoring, each
   counts as a body of its own. Parts that should be left out go into `excluded`.

## Part identifiers

Any of these forms may appear in `parts` and `excluded`:

| Form | Meaning |
|---|---|
| `A/B/C` | Names along the assembly tree, matched at the end of the route, so the path may start at any ancestor (`B/C` also works). A name is a STEP product name or an instance name. |
| `NAME` | Every occurrence with that name, anywhere. |
| `NAME#k` | The k-th (from 1) child with that name under the same parent, in the order OCP's `XCAFDoc_ShapeTool.GetComponents_s(parent_label, labels, False)` returns them; at the top level, `XCAFDoc_ShapeTool.GetFreeShapes` order. This is not the STEP entity-number order. Siblings are counted within the kind of name used (product names with product names, instance names with instance names). |
| `PRODUCT/solid#k` | In a file without assembly structure, the k-th solid of a product in `TopExp_Explorer(shape, TopAbs_SOLID)` order. A single-solid file is one part. |
| `@center:[x, y, z]` | The one leaf whose axis-aligned bounding-box centre (global frame, `length_unit`) lies within `center_tolerance` (top-level field, default 0.5 mm). No leaf or several leaves inside the tolerance is a failed identifier. Always a single leaf. |
| `occ:...` | An occurrence ID from a cadtwin inventory. |

An identifier that reaches an assembly selects every leaf below it. Names containing `/`, `*` or `?`
cannot be written as a path segment; use `@center` for those parts.

Example: in the hinged box the four screws are added in the order (8, 8), (92, 8), (8, 72), (92, 72) mm,
so `HINGED_BOX/ISO 4762 M3x8#2` is the screw at (92, 8).

## What the scorer reports

1. Identifier failures, separately from grouping quality, by reason: no such name path, ordinal out of
   range, no leaf at the centre, several leaves at the centre. Also how many identifiers used each form.
2. Grouping: leaf accuracy (truth and result bodies paired by largest overlap), pairwise precision, recall
   and F1 over "these two leaves are in the same body", body-count difference, unassigned leaves.
3. Joints between paired bodies: found, missing, extra, reversed parent/child, type agreement, axis angle
   error (degrees), distance between the two axis lines for rotating joints (metres).
4. Detachable bodies found and extra.
