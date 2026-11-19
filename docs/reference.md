# Reference

The MCP server `cadtwin-rigid` (`python -m cadtwin.rigid.server`, or the `cadtwin-rigid` script) and the
evaluation CLI `cadtwin-eval`. For a first look start with the [README](../README.md); this page is the
detail behind it.

## The tools

| Tool (pipeline order) | What it does |
|---|---|
| `step_inventory(step_path, output_dir)` | Background job: STEP → `inventory.json` (parts, placed occurrences, world matrices, metres) and one BREP per part. |
| `job_status(job_id)` | `queued` / `running` / `succeeded` / `failed`, with stage, time, memory, result or error. |
| `rigid_contract(inventory_path, contract_path, actor, note)` | Writes a draft if the contract is missing (every leaf in one fixed body `base`, up axis pending, collision `convex_decomposition`), checks it and records a version when the file changed. |
| `rigid_questions(inventory_path, contract_path, interview_dir, follow_up_path="", reopen="")` | `kinematics.json` (up axis, bodies, detachables, joints, limits, homes, open questions) and `dynamics.json` (mass of each body that moves, actuated or passive, effort/velocity and acceleration per moving joint, the motion sequence of the actuated joints, default density): one question per unknown or unconfirmed contract field, with empty answer slots; identical bodies (same part definitions and fields) or identical joints share one question with `targets`, applied to each. `reopen` asks again questions answered `"unknown"` before (ids or fields such as `effort_velocity`), for new evidence such as a measurement. |
| *(the user or the agent)* | The user fills both files, or the agent asks each question in English and writes the value in `answer` (`"unknown"` when they do not know; both empty skips) and the user's own words in `text` (optional but recommended). |
| `rigid_apply(inventory_path, contract_path, interview_dir)` | Checks every answer, applies the valid ones (kinematics first) as one human version and writes `applied.json` with each outcome and a `follow_up` list (rejected answers and conflicts). |
| `part_step(inventory_path, leaf, output_path)` | Background job: one leaf as a millimetre STEP file in its part frame, to cut a piece from it with code, with its volume, solids and cylindrical faces. |
| `rigid_split(inventory_path, contract_path, output_dir)` | Background job, only when the user asked for it: cuts the splits the user answered yes into a new inventory (pieces as leaves, BREPs, a STEP of the pieces). |
| `rigid_build(inventory_path, contract_path, output_dir, review, interview_dir, revisions_path, compare_inventory_path)` | Background job: the package in `<output_dir>/contract` and the review page `review/review.html`. Optional for the page: `interview_dir` (its questions, numbered as asked), `revisions_path` (CAD changes `{name, change, parts, note, estimate}`) and `compare_inventory_path` (changed parts get boxes). `report.json` `stability`: open-surface parts, bodies touching nothing, free bodies not held up. |

A follow-up happens at most once and only for the `follow_up` items of `applied.json`, text or "no" answers the
agent cannot turn into contract edits for sure, and the bodies and joints the agent built from the answers:
`rigid_questions(follow_up_path=<applied.json>)` into a new folder writes only those questions. A conflict is an
answer about a body or joint answered "no" in the same interview (not the default body), or a joint answered
passive and given effort/velocity; it is not applied. `"unknown"` is final and not asked again unless a later
`rigid_questions(reopen=...)` asks it again. An answer with `answered_by` `"measurement"` or `"document"` is
recorded with that evidence kind, so measured values stay apart from the user's words. The MCP
never asks the user itself, never fills in a value and never modifies the STEP file. The contract format is the resource `rigid://contract`
(`src/cadtwin/rigid/contract_schema.json`); question rules and file formats are in `docs/rigid_questions.md`.

### The contract (rigid_contract.v2)

1. Bodies select CAD leaves (by occurrence id, name path, name or centre); one `default_body` takes every leaf
   no other body claims. Joints (`revolute`, `continuous`, `prismatic`, `fixed`) join bodies into a forest.
   Bodies may be `detachable` (free objects). Functional spaces are `void` (must stay empty) or `support`.
2. Bodies, joints and the up axis carry a `status` (`confirmed`, `inferred`, `pending`) and evidence
   `{kind, ref, text}` (not needed for the default body or a pending up axis); an applied answer adds interview
   evidence with the user's words, else the answer as written. Answers to open and agent questions and every `"unknown"` go into the
   contract's `interview` list, and every version is logged (`<contract>.log.jsonl`, snapshots in
   `<contract>.history/`).
3. Unknown values stay `null` and are reported as `pending`: joint limits, home positions, masses, densities,
   actuation, the up axis. A revolute or prismatic joint with an unknown limit is written as a fixed joint
   (`locked_pending`). An unknown joint velocity is written as 1000 (no limit; Isaac Sim's importer turns 0
   into a frozen joint) and an unknown effort as 0; both are listed under `assumptions`. A joint answered
   passive (`actuated: false`) is written with effort 0 as its true value (no actuator); `rigid_apply` also sets
   its null `limits.effort` to 0 in the contract. A body's `mass_kg`
   scales its inertia; without it, mass is CAD volume x density.
4. `up_axis: {axis: ±X|±Y|±Z, status, evidence}`. A confirmed or inferred axis turns the whole package by one
   fixed rotation so that it becomes +Z (meshes, link frames, joints, functional spaces, mass properties).
   Missing or pending: +Z, reported as pending and as an assumption. Contract coordinates, selectors and
   `grouping.json` stay in the STEP frame; `scene.json` and `report.json` record `up_axis {axis, assumed,
   rotation}`.
5. `splits` cut a solid that the user says moves in parts: one leaf, how to cut it (`method`: `planes`, a region
   of half-spaces in the STEP frame with normals into the piece; `solids`, solids the leaf already has; `pieces`,
   a STEP file cut with Python code from `part_step`'s file, with its `step_sha256` and `cad_tool`) and
   the user's words as interview evidence. The question shows a drawing of the pieces;
   `rigid_split` cuts only splits whose yes is in the contract log and unchanged since, with OpenCASCADE booleans
   in a child process (`CADTWIN_SPLIT_TIMEOUT_S`, default 600 s), into a new inventory: the leaf becomes an
   assembly of `<name>` pieces and `rest`, with the same STEP hash, `split_from` and `splits` (who approved
   what). Volumes must add up within 0.1 %. The package report lists the splits.
6. Collision methods, per contract or per body: `convex_decomposition` (default: CoACD per BREP solid with its
   published default parameters and seed 0, each part definition once; see below), `convex_hull_per_solid`,
   `convex_hull_per_leaf`, `convex_hull` (one per body), `box`, `voxel_cuboids` (`pitch_m`, at most 3,000,000
   cells per body), `primitives` (declared boxes, cylinders, tubes, convex sets, differences) and `none`. Every
   piece keeps at most 64 vertices (GPU PhysX limit).

### The package

```
<output_dir>/contract/
  <articulation>.urdf   one per joint tree; detachable bodies float
  meshes/               <body>_visual.stl, <body>_cNNN.obj (convex collision pieces)
  scene.json            articulations, poses, locked_pending joints, up_axis (Z-up package frame, metres);
                        actuated and passive joint lists only when the contract knows a joint's actuation
  grouping.json         the grouping as rigid_grouping.v1 (STEP frame)
  report.json           counts, bodies, joints, functional-space checks, pending, assumptions, issues,
                        questions, up_axis, convex_decomposition, tessellation, provenance
  manifest.json         size and SHA-256 of every file above (review/ is written after it and not listed)
  review/review.html    offline review page (three.js r147 copied next to it)
```

`report.json` keeps four channels apart: `pending` (values left unknown), `assumptions` (values the tool filled
in; friction and restitution are always listed as simulator defaults, not asked), `issues` (geometry, build
and contract problems) and `checks_passed` / `checks_failed` (functional spaces
and the collision budget; a failed check fails the build job, but the package is written). `questions` holds the
contract's open questions. Every package says `isaac_runtime_tested: false`. `convex_decomposition` holds the
CoACD version and parameters, `workers`, `timeout_s`, totals (`solids`, `fallbacks`, `seconds` summed over
solids, `cpu_seconds`, `wall_seconds`) and `per_solid` (`part_id`, `solid`, `triangles`, `pieces`, `seconds`,
`cpu_seconds`, `fallback`: null or why the solid kept its convex hull).

The review page shows the model in 3D (click a body to select it; collision shapes and functional spaces on
demand), joint sliders and Play all (a kinematic preview; pending limits use a preview range), short tables of
bodies (with mass), joints (tagged actuated or passive when known) and functional spaces, the open questions
with their current values, and the assumptions.

After the joints, Play all takes each detachable body out along its removal plan (`removal` in the page data),
a geometric search for a straight line, or a lift and then a slide, on the collision pieces; not a motion
planner. It tries the zero pose, then one joint at a time at its upper and then its lower limit (joints with
unknown limits are skipped), and in each state +Z, +X, -X, +Y, -Y, -Z, then the smallest lift (up to the
body's height) after which +X, -X, +Y or -Y is free. The body, its joint children and the bodies resting on it
must move past their extent and every piece in their way, with 0.5 mm of overlap allowed (less for pieces
under 2 mm thick) and overlaps already present at the zero pose left as they are. A detachable rides on its
support (the body under it or holding it on three sides), so a vial goes out with its drawer. Bodies with the
same plan move together; a body with no free path stays in place, pulses and is captioned "no straight removal
path found". The search stops after 3 s per detachable and 30 s per page, reading the pieces included (then
"removal search ran out of time"); `?detachables=mark` only marks the detachables.

Meshing and decomposition run in worker processes with time limits: OpenCASCADE meshing cannot be interrupted
and some B-spline faces never finish. A part over its time is meshed face by face, skipping faces that still do
not finish. CoACD runs every solid to the end, `CADTWIN_COACD_WORKERS` solids at a time in separate processes
(largest first); the pieces are assembled by part and solid index, so the package does not depend on the number
of workers. `CADTWIN_DECOMPOSE_TIMEOUT_S` only catches hangs: a solid whose run fails or hangs keeps its convex
hull. Every fallback is counted and listed under `issues`.

## Isaac Sim rest bench

A job folder holds `job.json`, copied packages, the Isaac-side script (`isaac_bench.py`, which
does not import cadtwin), `isaac_scene.py` and `run.sh`. It runs on the machine with Isaac Sim; nothing is sent:

```
ISAAC_SIM_ROOT=/path/to/isaac-sim bash run.sh /path/to/results
```

1. `bench` (evaluation, `cadtwin-eval isaac-jobs`): each package on a fresh stage, timed repeats, then a
   `static_free` rest run sampled at about 30 Hz and, with moving joints, a `static_drive_hold` run with every
   moving joint held by a position drive. It reports import and step times, rigid bodies built, drift from the
   CAD pose (collision-box corners), frozen and locked joints, sag (free minus held) and failures.
2. `isaac_result.json` (isaac_result.v1) is rewritten after every entry; only entries actually imported and
   stepped carry `isaac_runtime_tested: true`, and `settings` lists only the settings the job has.

## Evaluation (`eval/`)

```
cadtwin-eval run MANIFEST --out DIR [--inventory-cache DIR] [--variants contract,leaf_links,single_hull]
                                    [--no-review] [--public-bundle DIR]
cadtwin-eval score TRUTH RESULT --inventory INVENTORY [--package DIR] [--history] [--json OUT]
cadtwin-eval spaces --truth TRUTH --inventory INVENTORY --urdf A.urdf [B.urdf ...] [--grouping G] [--json OUT]
cadtwin-eval review-video PACKAGE_DIR --out VIDEO.mp4 [--simplify PATTERN ...] [--parts FILE] [--credits FILE]
                                      [--title NAME] [--fps 30] [--size 1920x1080] [--detachables extract|mark]
cadtwin-eval public-bundle RUN_DIR [--manifest MANIFEST] --out DIR
cadtwin-eval isaac-jobs RUN_DIR --out JOB_DIR [--variants ...] [--models ...] [--no-visuals] [--repeats N]
                                [--settle-seconds S] [--no-drive-hold]
cadtwin-eval collect RUN_DIR --isaac RESULT.json [RESULT.json ...]
```

1. `run` reads a `batch_manifest.v1`, builds the variants, scores against a truth (read only after the build)
   and writes `metrics.csv`, `metrics.jsonl`, `review_index.html` and `batch_log.jsonl`. A failing model is
   recorded and the run moves on; every row carries the code version. `--out` folders must be new or empty.
   Paths are relative to the manifest; `contract`, `truth`, `variants` and `source` are optional:
   `{"schema": "batch_manifest.v1", "defaults": {"variants": ["contract", "leaf_links", "single_hull"]},
   "models": [{"id": "box", "kind": "own", "step": "box.step", "contract": "box.contract.json",
   "truth": "box.grouping.json", "source": {"url": "...", "license": "..."}}]}`.
2. Baselines from the same inventory and plan: `leaf_links` (one link per leaf, fixed to the first leaf of its
   plan body, one hull per leaf) and `single_hull` (the plan's bodies, one hull per body). They keep every other
   plan field, so they get the contract's up-axis rotation.
3. `score` compares groupings (leaf accuracy, pairwise F1, joint errors, detachables; identifier failures apart);
   `--history` scores every contract version with the questions answered so far. Truth functional spaces (STEP
   frame) are turned into a package's frame by its recorded up-axis rotation, for `score --package` and for
   `spaces` on cadtwin packages (any other URDF is taken as STEP-frame).
4. `isaac-jobs` writes one bench job with its own defaults (`cadtwin_eval.isaac_job.DEFAULTS`); `collect` reads
   current `isaac_result.v1` files into `metrics_isaac.csv`.
5. `review-video` records the review page's Play all as an mp4 (headless Chrome or Edge, ffmpeg); `--simplify`
   and `--parts` draw matching vendor parts as one box per body; `--detachables mark` keeps the detachable
   bodies in place (highlighted) instead of taking them out along their removal plans.

## Environment variables

| Variable | Default | Use |
|---|---|---|
| `CADTWIN_STATE_DIR` | `%LOCALAPPDATA%/cadtwin/jobs` | Job folders. |
| `CADTWIN_MAX_RSS_GB` | `24` | A job worker stops itself above this memory. |
| `CADTWIN_PART_TIMEOUT_S` | `180` | Meshing a part longer than this switches to face-by-face meshing. |
| `CADTWIN_FACE_TIMEOUT_S` | `30` | In that fallback, a slower face is skipped. |
| `CADTWIN_DECOMPOSE_TIMEOUT_S` | `1800` | Hang guard per CoACD solid (not a quality cutoff); a hung solid keeps its convex hull. |
| `CADTWIN_COACD_WORKERS` | `4` | CoACD worker processes at once (`1`: one solid at a time); a large solid takes about 1 GB. |
| `CADTWIN_SPLIT_TIMEOUT_S` | `600` | Time limit of one cut or split drawing (child process). |
| `CADTWIN_COACD_CACHE` | `%LOCALAPPDATA%/cadtwin/coacd` | Stored CoACD results, one file per solid keyed by its input mesh and the CoACD version and settings; a changed part is decomposed again. `off` turns it off. |
| `CADTWIN_HANG_DUMP_S` | unset | Diagnostics: cadtwin-rigid dumps all thread stacks after this many seconds. |
| `CADTWIN_CHROME`, `CADTWIN_FFMPEG` | found automatically | Browser and ffmpeg for review videos. |
| `CADTWIN_KEEP_APP` | unset | `1` keeps Isaac Sim open after a job. |
| `CADTWIN_LARGE_STEP_FILES` | unset | Paths for the opt-in large-file test. |

## Third-party software

1. OpenCASCADE (LGPL-2.1 with the OCCT exception) through the cadquery-ocp bindings (Apache-2.0): STEP reading,
   BREP, meshing and exact mass properties.
2. trimesh and rtree (MIT), numpy, scipy and psutil (BSD-3-Clause), fastmcp (Apache-2.0); websockets
   (BSD-3-Clause, `eval` extra); matplotlib (PSF-style, installed with the `cad` extra, not imported by cadtwin).
3. CoACD 1.0.14 (MIT) for convex decomposition: X. Wei, M. Liu, Z. Ling, H. Su, "Approximate Convex
   Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search", ACM Transactions on Graphics
   41(4), SIGGRAPH 2022.
4. three.js r147 (MIT, npm `three@0.147.0`), vendored in `src/cadtwin/rigid/review_assets/` with
   `LICENSE-three.txt` and copied next to every review page.
5. NVIDIA Isaac Sim 6.1 is the target simulator; it is not included and runs the job folders on its own machine.
6. No CAD program and no MCP server of one is used. The CAD of stage 2 and a piece cut from a part are made by
   Python code on the OpenCASCADE kernel (`cadquery-ocp`, LGPL-2.1 with the OpenCASCADE exception), the kernel the
   server reads STEP files with; CadQuery (Apache-2.0) is optional in the environment of the agent
   ([2_cad/README.md](https://github.com/SDLPARK/sdlforma/blob/main/2_cad/README.md)).
