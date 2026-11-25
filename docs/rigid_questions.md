# The interview — rigid_interview.v1 (kinematics.json, dynamics.json) and rigid_applied.v2

The MCP never asks the user itself and never guesses. `rigid_questions` writes the questions that a contract's
unknown or unconfirmed fields raise into two files, each holding its questions and empty answer slots; the user
fills both (or the agent asks each question in English and writes the user's words); `rigid_apply` checks the
answers and writes them into the contract as one new version. Each round gets a new folder: `rigid_questions`
refuses one that already holds an interview, so answers are never overwritten. The STEP file is never modified.

## Rules (from the contract's fields and, for `broken`, `floating` and `support`, the CAD geometry; the same for every model)

| Part | Rule | When | Kind | What a valid answer does |
|---|---|---|---|---|
| kinematics | `up_axis` | `up_axis` missing, pending or inferred | choice of ±X, ±Y, ±Z | sets the axis, status confirmed |
| kinematics | `body` | a non-default body not confirmed | confirm | yes: confirmed, no: pending (the agent regroups) |
| kinematics | `detachable` | an unconfirmed body marked detachable | confirm | sets `detachable` |
| kinematics | `default_body` | other bodies exist and the default body is not confirmed | confirm | yes: confirmed, no: pending |
| kinematics | `joint` | a joint not confirmed | confirm | yes: confirmed, no: pending |
| kinematics | `limits` | a revolute or prismatic joint without both limits | numbers [lower, upper], rad or m | sets both limits |
| kinematics | `home` | a moving joint without home | number, rad or m (within known limits) | sets home |
| kinematics | `broken` | a body with leaves that are only open surfaces (no closed solid) | confirm | yes: those leaves are added to `excluded` (they leave every body), no: kept as shapes without mass |
| kinematics | `floating` | a non-default body that is not free and whose bounds touch no other body (0.5 mm) | choice: fixed to a part next to it / held by a part missing from the CAD / right as drawn | kept in the contract's `interview` list for the agent |
| kinematics | `support` | a free (detachable, unjointed) body that nothing holds up: no contact within 1 mm on a surface facing up, or contacts that do not surround its centre of mass (needs the up axis) | choice: fixed, not free / held by a part missing from the CAD / held as drawn | fixed: `detachable` false; the others are kept in `interview` |
| kinematics | `split` | a split not confirmed and not yet cut | confirm, with a drawing of the pieces | yes: confirmed (rigid_split may cut it), no: pending |
| kinematics | `open` | no moving joint / no functional space | text | kept in the contract's `interview` list |
| dynamics | `mass` | a body whose mass matters, without `mass_kg` | number, kg, > 0 | sets `mass_kg` (inertia is scaled to it) |
| dynamics | `actuated` | a moving joint with `actuated` null | choice actuated / passive | sets `actuated` true / false; passive also sets a null `limits.effort` to 0 (same evidence, velocity unchanged) |
| dynamics | `effort_velocity` | a moving joint, not passive, without effort or velocity | numbers [effort, velocity], N*m, rad/s or N, m/s, > 0; null for a value not known | sets `limits.effort` and `limits.velocity` (the given ones) |
| dynamics | `acceleration` | a moving joint, not passive, without `limits.acceleration` | number, m/s^2 or rad/s^2, > 0 (a measured lower bound is said in text) | sets `limits.acceleration`; `rigid_build` writes it with effort and velocity to `scene.json` `drives` |
| dynamics | `motions` | an actuated (or not yet answered) moving joint and no `motions` | steps: a list of {joint, to, start_s or after (an earlier step's index), wait_s, speed (optional, > 0, within the velocity limit)} | sets `motions` {steps, status, evidence}; `to` must lie within the joint's limits; `rigid_build` writes the steps to `scene.json` `motions` |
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

A split question draws the pieces before the user answers: `split_<name>.html` in the interview folder, one page
per cut leaf, and its `context` gives the page (`preview`), each piece's volume and size and the volume kept. A
region that misses the part, or takes all of it, fails `rigid_questions` before anything is written. A split added
after round 0 is new and is asked in round 1. Only a split answered yes is cut, by `rigid_split`, and only as it
stood when the user said yes.

How a piece is cut (`method`): `solids` takes solids the leaf already has (no geometry changes; `part_step` lists
them); `pieces` takes a STEP file cut with Python code from `part_step`'s file, along faces the part already has
(same frame, any unit; its SHA-256 in `step_sha256`, so a changed file needs a new yes; `cad_tool` says what cut
it, `"python"`); `planes` cuts half-spaces here, which is enough when the cut is flat. No CAD program is used:
the code works on the OpenCASCADE kernel of the environment ([`2_cad/cadkit.py`](https://github.com/SDLPARK/shape/blob/main/2_cad/cadkit.py): `read_step`,
`cut`, `common`, `Module.save`). A piece must lie in what is left of the part (99.5 % of its volume); the rest is
computed here, so code that only cuts away the housing still gives an exact shaft.

A body's mass matters when it is not welded to a fixed base: its articulation has no fixed base (a detachable
root), or the path to its root has a revolute, continuous or prismatic joint (also one whose range is assumed
for want of limits). Friction, restitution and springs are not asked; the report says they are simulator defaults.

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
"value"}]}`. An op without `value` takes the answer; a confirm question applies its patch on "yes". When the
answers differ in what they change, give `"patches": {<answer>: [ops], ...}` instead, one entry per option; an empty
list says that this answer leaves the contract as it is (it is still recorded as the person's answer). Applied agent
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
