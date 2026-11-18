# Guidelines

The working guidelines of the rigid-body CAD tool `cadtwin-rigid` you can use. Where they mention asking the user, the person answers through the questionnaire files described in the task statement.

## Working guidelines

cadtwin-rigid reduces a CAD assembly (STEP) to the fewest rigid bodies a simulation needs, as written
in a rigid-body contract (rigid_contract.v2; read rigid://contract before editing one). The STEP file
is never modified.
Order: step_inventory -> job_status -> rigid_contract (writes the draft) -> rigid_questions (writes
kinematics.json and dynamics.json into interview_dir) -> the user fills both files, or you ask each
question in English and write the value into answer ("unknown" when the user does not know) and the
user's own words into text (optional but recommended) -> rigid_apply -> rigid_build -> job_status ->
show the user review/review.html. Follow up at most once, and only for the follow_up items of
applied.json, text or "no" answers you cannot turn into contract edits for sure, and the bodies and
joints you built from the answers: rigid_questions(follow_up_path=<applied.json>) into a new
interview_dir, then rigid_apply. With no follow_up, no unclear answer and nothing new, build right away.
The interview is always in English, including questions you add.
Never guess limits, home positions, masses, actuation or the up axis: leave them null or pending; the
package reports them. You may add your own questions to the files (asked_by "agent", with a patch) or
edit the contract yourself and record it with rigid_contract. A package is static
(isaac_runtime_tested=false) until a simulator run says otherwise.

## Contract format (rigid_contract.v2), rules and example

```json
{
 "schema": "rigid_contract.v2",
 "purpose": "A rigid-body contract for a simulation twin. Decide which CAD leaf parts move together (one rigid body), how bodies are jointed, which bodies are detachable, which functional spaces must stay open, and which way is up. Everything else about a body is computed from the CAD.",
 "fields": {
  "step_sha256": "SHA-256 of the STEP file (inventory.source.sha256); the build refuses a contract written for another file.",
  "up_axis": "{\"axis\": \"+X\"|\"-X\"|\"+Y\"|\"-Y\"|\"+Z\"|\"-Z\", \"status\", \"evidence\"}: the STEP axis that points up (against gravity). The build follows a confirmed or inferred value (evidence required) and turns the package by one fixed rotation so that it becomes +Z (+Y: Rx(+90), -Y: Rx(-90), +X: Ry(-90), -X: Ry(+90), -Z: Rx(180)). Missing or pending: +Z, reported as pending and as an assumption. All contract coordinates and selectors stay in the STEP frame.",
  "default_body": "Name of the fixed body that receives every leaf not selected elsewhere. Usually 'base'.",
  "bodies[]": {
   "name": "Letters, digits, underscore; starts with a letter.",
   "select": "List of selectors: {\"id\": \"occ:...\"} | {\"path\": \"ASSY/SUB/PART#2\"} | {\"name\": \"LID*\"} | {\"center_m\": [x,y,z]}. An assembly selects all leaves below it. Names are product or instance names; #k is the k-th sibling with that name in XCAFDoc_ShapeTool.GetComponents order.",
   "status": "confirmed | inferred | pending",
   "evidence": "Required (except for the default body): [{\"kind\": part_name|assembly|document|geometry|interview|design, \"ref\": \"where\", \"text\": \"what it shows\"}]",
   "detachable": "true for a free object (its own floating articulation).",
   "density_kg_m3": "Optional. Otherwise defaults.density_kg_m3, else 2700 (reported as an assumption).",
   "mass_kg": "Optional total mass; inertia is scaled to it.",
   "collision": "Optional override: {\"method\": ..., \"primitives\": [...], \"pitch_m\": ...}"
  },
  "excluded[]": "[{\"select\": [...], \"reason\": \"...\"}] leaves left out of the package.",
  "joints[]": {
   "type": "revolute | continuous | prismatic | fixed",
   "parent, child": "Body names. Each body has at most one parent; the joint graph is a forest.",
   "origin_m": "A point on the axis, world frame of the STEP file, metres (prismatic: optional).",
   "axis": "Direction in the world frame of the STEP file.",
   "limits": "{\"lower\": rad|m, \"upper\": rad|m, \"effort\": N|Nm, \"velocity\": rad/s|m/s} - null values stay pending; a revolute or prismatic joint with a pending limit is written as a fixed joint in the URDF, an unknown velocity as 1000 (no limit; 0 would stop the joint in Isaac Sim).",
   "home": "null unless known.",
   "actuated": "true: driven by an actuator (effort and velocity are its limits); false: passive, moved only by contact, gravity or hand (effort 0 is its true value); null: unknown.",
   "status, evidence": "As for bodies; evidence is required."
  },
  "functional_spaces[]": {
   "name": "Unique.",
   "body": "The body whose own collision pieces must respect this space.",
   "kind": "void (probes must stay outside every piece) | support (probes within tolerance_m of a piece)",
   "shape": "{\"shape\": \"cylinder\", \"center_m\", \"axis\", \"radius_m\", \"length_m\"} | {\"shape\": \"box\", \"min_m\", \"max_m\"} | {\"shape\": \"disk\", \"center_m\", \"normal\", \"radius_m\"} - or give points_m directly.",
   "tolerance_m": "Support only; default 0.001.",
   "basis": "Why this space matters."
  },
  "collision": {
   "default": "convex_decomposition (default: CoACD per solid with its published default parameters and seed 0; every solid runs to the end; one that fails or hangs past CADTWIN_DECOMPOSE_TIMEOUT_S, a hang guard of 1800 s by default, keeps its convex hull) | convex_hull_per_solid | convex_hull_per_leaf | convex_hull (one per body) | box | voxel_cuboids (needs pitch_m) | primitives | none",
   "primitives": "Per body: box{min_m,max_m} | cylinder{center_m,axis,radius_m,length_m} | tube{center_m,axis,inner_radius_m,outer_radius_m,length_m,sectors} | convex{points_m} | difference{stock, cutter}",
   "omit_select": "Selectors of leaves that get no collision piece (kept in visual and mass).",
   "omit_below_extent_m": "Leaves smaller than this get no collision piece.",
   "max_hull_vertices": "Default 64 (GPU PhysX limit); larger hulls are reduced from the inside."
  },
  "defaults": {"density_kg_m3": "Default density.", "open_shell_mass": "'error' (default) or 'estimate' (bounding box x density x 0.3, reported).", "evidence": "Written by rigid_apply with a density answer: [{\"kind\": \"interview\", \"ref\": \"defaults.density_kg_m3\", \"text\": the user's words}]."},
  "visual": {"linear_deflection_m": "default 0.0002", "relative_deflection": "default 0.002", "angular_deflection_rad": "default 0.35"},
  "budget": {"max_collision_elements": "Optional cap; the build fails above it."},
  "interview": "Written by rigid_apply: answers to open and agent questions and every \"unknown\" answer, [{\"question_id\", \"question\", \"answer\", \"text\"}] (with \"targets\" for a question on identical bodies or joints); a question listed here is not asked again, for any of its targets."
 },
 "rules": [
  "Ask, do not guess: moving bodies, joint axes, detachable parts, functional spaces and the up axis come from the user, documents or clear geometry, and each is backed by evidence.",
  "Leave unknown limits, home positions, masses, actuation and the up axis null or pending; the build reports them as pending.",
  "Mark a value confirmed only after the user confirmed it: rigid_questions lists what is open, rigid_apply records the answers.",
  "The interview has two parts: kinematics.json (up axis, bodies, joints, limits, homes, open questions) and dynamics.json (mass of each body that moves, actuated or passive, effort and velocity, default density).",
  "After editing the file yourself, call rigid_contract so the edit becomes a version."
 ],
 "example": {
  "schema": "rigid_contract.v2",
  "step_sha256": "<sha256 of the STEP file>",
  "up_axis": {"axis": "+Z", "status": "confirmed",
   "evidence": [{"kind": "interview", "ref": "up_axis", "text": "the box stands on its base plate, lid on top"}]},
  "default_body": "base",
  "bodies": [
   {"name": "base", "select": [], "status": "confirmed",
    "collision": {"method": "primitives", "primitives": [
     {"shape": "difference", "stock": {"shape": "box", "min_m": [0, 0, 0], "max_m": [0.1, 0.08, 0.02]},
      "cutter": {"shape": "cylinder", "center_m": [0.05, 0.04, 0.015], "axis": [0, 0, 1], "radius_m": 0.015, "length_m": 0.02}}]}},
   {"name": "lid", "select": [{"path": "HINGED_BOX/LID_ASSY"}], "status": "confirmed",
    "evidence": [{"kind": "assembly", "ref": "HINGED_BOX/LID_ASSY", "text": "lid and pin form one sub-assembly"},
                 {"kind": "interview", "ref": "Q1", "text": "the lid swings open about the pin"}]},
   {"name": "sample", "select": [{"name": "SAMPLE"}], "detachable": true, "status": "confirmed",
    "evidence": [{"kind": "interview", "ref": "Q2", "text": "the sample is lifted out by hand"}]}
  ],
  "joints": [
   {"name": "lid_hinge", "type": "revolute", "parent": "base", "child": "lid",
    "origin_m": [0, 0.08, 0.025], "axis": [-1, 0, 0],
    "limits": {"lower": 0, "upper": null}, "home": null, "status": "confirmed",
    "evidence": [{"kind": "geometry", "ref": "HINGE_PIN", "text": "pin axis along X at y=80 mm, z=25 mm"}]}
  ],
  "functional_spaces": [
   {"name": "pocket", "body": "base", "kind": "void", "basis": "the sample sits in this pocket",
    "shape": {"shape": "cylinder", "center_m": [0.05, 0.04, 0.0125], "axis": [0, 0, 1], "radius_m": 0.014, "length_m": 0.014}}
  ],
  "collision": {"default": "convex_decomposition", "omit_select": [
   {"center_m": [0.008, 0.008, 0.016]}, {"center_m": [0.092, 0.008, 0.016]},
   {"center_m": [0.008, 0.072, 0.016]}, {"center_m": [0.092, 0.072, 0.016]}]}
 }
}
```

# The interview — rigid_interview.v1 (kinematics.json, dynamics.json) and rigid_applied.v2

The MCP never asks the user itself and never guesses. `rigid_questions` writes the questions that a contract's
unknown or unconfirmed fields raise into two files, each holding its questions and empty answer slots; the user
fills both (or the agent asks each question in English and writes the user's words); `rigid_apply` checks the
answers and writes them into the contract as one new version. Each round gets a new folder: `rigid_questions`
refuses one that already holds an interview, so answers are never overwritten. The STEP file is never modified.

## Rules (from the contract's fields only, the same for every model)

| Part | Rule | When | Kind | What a valid answer does |
|---|---|---|---|---|
| kinematics | `up_axis` | `up_axis` missing, pending or inferred | choice of ±X, ±Y, ±Z | sets the axis, status confirmed |
| kinematics | `body` | a non-default body not confirmed | confirm | yes: confirmed, no: pending (the agent regroups) |
| kinematics | `detachable` | an unconfirmed body marked detachable | confirm | sets `detachable` |
| kinematics | `default_body` | other bodies exist and the default body is not confirmed | confirm | yes: confirmed, no: pending |
| kinematics | `joint` | a joint not confirmed | confirm | yes: confirmed, no: pending |
| kinematics | `limits` | a revolute or prismatic joint without both limits | numbers [lower, upper], rad or m | sets both limits |
| kinematics | `home` | a moving joint without home | number, rad or m (within known limits) | sets home |
| kinematics | `open` | no moving joint / no functional space | text | kept in the contract's `interview` list |
| dynamics | `mass` | a body whose mass matters, without `mass_kg` | number, kg, > 0 | sets `mass_kg` (inertia is scaled to it) |
| dynamics | `actuated` | a moving joint with `actuated` null | choice actuated / passive | sets `actuated` true / false; passive also sets a null `limits.effort` to 0 (same evidence, velocity unchanged) |
| dynamics | `effort_velocity` | a moving joint, not passive, without effort or velocity | numbers [effort, velocity], N*m, rad/s or N, m/s, > 0 | sets `limits.effort` and `limits.velocity` |
| dynamics | `density` | no default density and a body without density or mass | number, kg/m^3 | sets `defaults.density_kg_m3` |

The limits and home questions say which way is positive, with the joint's axis: right-handed about the axis
(thumb along it) for revolute and continuous joints, along the axis for prismatic ones. The review page draws
each moving joint's axis as an arrow toward +axis.

Identical bodies and joints are asked once. Non-default bodies whose leaves are the same multiset of part
definitions (placements may differ), with the same status, detachable, density and mass, form a group of two or
more; so do joints with the same type, parent, axis direction (same sign) and known fields (limits, home,
actuated, status) whose children are in one body group. Each rule then asks one question for the group:
`targets` lists the members, `path` their pointers, `context` the count, the first 12 names and the shared part
names, and the id names the first member and how many others there are (`bodies[tube_001+191].mass_kg`,
`joints[drawer_1+5].limits`). `rigid_apply` writes the answer into every member, each with the evidence; a "no"
to a group's body or joint question refuses every member, and `"unknown"` holds for every member. A follow-up of
a group carries its `targets`; in round 1 only members that are alike in being new and in the follow-up covering
them share a question. A body or joint without an identical twin is asked as above, unchanged.

A body's mass matters when it is not welded to a fixed base: its articulation has no fixed base (a detachable
root), or the path to its root has a revolute, continuous or prismatic joint (also one still locked for pending
limits). Friction, restitution and springs are not asked; the report says they are simulator defaults.

Every applied answer adds evidence `{"kind": "interview", "ref": <question id>, "text": <the user's words, else the
answer as written>}` to the
body, joint or `up_axis` it changed (a density answer to `defaults.evidence`). `"unknown"` is final: it goes into
the contract's `interview` list, and a question listed there is not asked again.

## kinematics.json and dynamics.json

```json
{"schema": "rigid_interview.v1", "part": "dynamics", "round": 0, "contract_path": "...", "contract_sha256": "...",
 "note": "For each question write the value in `answer`; `text` is your own words, optional but recommended ...",
 "questions": [
  {"id": "joints[lid_hinge].effort_velocity", "rule": "effort_velocity", "part": "dynamics",
   "path": "/joints/0/limits", "kind": "numbers", "question": "If joint 'lid_hinge' is actuated: what are its maximum force (torque) and maximum speed?",
   "fields": ["effort", "velocity"], "unit": "N*m, rad/s", "current": {"value": [null, null], "status": "pending"},
   "context": {"type": "revolute", "parent": "base", "child": "lid", ...}, "why": "...", "target": "lid_hinge",
   "asked_by": "mcp", "answer": [2.5, 3.0], "text": "2.5 N m stall torque, 3 rad/s", "answered_by": "user"}]}
```

`answer` is the value; `text` the user's own words, optional but recommended (for a text question it alone is
enough; without it the evidence is the answer as written); `"unknown"` leaves the value unknown; empty `answer` and
`text` skip the question. `id` uses the names of
the contract's version log; `path` is a JSON pointer into the contract when the files were written; `context`
holds facts from the inventory (leaf count, leaf names, bounding box size in metres). The agent may add its own
questions in round 0, in English, into the file of their part: `{"id", "asked_by": "agent", "part", "question",
"kind", "options" | "unit" | "fields", "patch": [{"op": "set" | "add" | "remove", "path": <JSON pointer>,
"value"}]}`. An op without `value` takes the answer; a confirm question applies its patch on "yes". Applied agent
answers are kept in `interview`.

## rigid_apply and applied.json

Both files must exist, come from the same `rigid_questions` call and match the current contract. Kinematics
answers are applied first, then dynamics. Each answer ends as one of:

- `applied`: the value is written (the changed JSON pointers with values before and after);
- `unknown`: kept in `interview`, not asked again;
- `skipped`: empty answer and text; asked again by a later round-0 questionnaire, never as a follow-up;
- `rejected`: it does not fit its question (kind, options, unit, range, a value missing) or would make the contract
  invalid;
- `conflict`: it is about a body or joint answered "no" in this interview (body or joint question), including
  answers on joints whose parent or child is such a body; or the joint was answered passive and also given
  effort/velocity (neither is applied).

```json
{"schema": "rigid_applied.v2", "round": 0, "contract_path": "...", "version": 3, "new_version": true,
 "answers": [{"question_id": "joints[lid_hinge].actuated", "part": "dynamics", "kind": "choice",
              "answer": "passive", "text": "it falls shut by itself", "answered_by": "user", "status": "conflict",
              "reason": "joint 'lid_hinge' was answered passive and also given effort/velocity"}, ...],
 "follow_up": [{"question_id": "joints[lid_hinge].actuated", "part": "dynamics", "reason": "conflict",
                "detail": "joint 'lid_hinge' was answered passive and also given effort/velocity"}],
 "names": {"bodies": ["base", "lid", "sample"], "joints": ["lid_hinge"]}, "contract_errors": []}
```

A "no" to `default_body` (something else also moves) makes no conflict. `applied.json` also records the body and
joint `names` of the contract after the apply. The contract gets one version with actor `human`; its log entry
lists every answer that was not skipped.

## The follow-up: at most once

With `follow_up` empty and every text answer clear, build right away. Otherwise
`rigid_questions(..., interview_dir=<new folder>, follow_up_path=<round 0 applied.json>)` writes round-1 files
holding only the follow-up questions still open in the current contract (regenerated by the same rules, each with
`follow_up_of`, `reason` and `detail`; a rejected or conflicting agent question is carried as it was), and the
questions on bodies and joints that were not in round 0's `names`: what the agent built from the answers, such as a
regrouped body or the parts the user described (`"reason": "new"`, `follow_up_of` the round-0 answer the new row
cites in its evidence, else null). The agent may add a round-1 question only with `"follow_up_of": <id of an
applied text answer or "no" answer of round 0>` and `"reason": "unclear"` (words it could not turn into contract
edits for sure); `rigid_apply` rejects other agent questions and MCP questions that are neither follow-ups nor
new. A `follow_up_path` whose applied.json is itself round 1 is
refused: values still open stay pending and the package reports them.
