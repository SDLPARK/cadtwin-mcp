# simulator: a package in Isaac Sim

A cadtwin package (`scene.json`, URDF files, meshes) says `isaac_runtime_tested: false` until it has been
imported and stepped in the simulator. Two checks do that. Both read the same job folder and run with the Python
of Isaac Sim (we used Isaac Sim 6.1, headless, on a Linux GPU machine).

## 1. Make a job folder

On the machine that holds the package:

```
uv run cadtwin-eval isaac-jobs RUN_DIR --out JOB_DIR
```

`RUN_DIR` holds packages as `<model>/<variant>/` (the layout `cadtwin-eval run` writes). For one package from
an interview, copy `result/package` to `RUN_DIR/<name>/contract/`. `JOB_DIR` then holds `job.json`, a copy of the
packages, the bench script and `run.sh`. Copy it to the simulator machine.

## 2. Rest test

```
ISAAC_SIM_ROOT=<Isaac Sim folder> bash JOB_DIR/run.sh RESULT_DIR
```

Every package is imported, left to settle and checked: the number of bodies and joints, the mass, how far a body
drifts, and whether the joints hold their home position under a position drive. Bring the result file back and
read it into the run folder with `cadtwin-eval collect RUN_DIR --isaac RESULT.json`. The drive gains are test
values, not actuator data ([../docs/reference.md](../docs/reference.md)).

## 3. Joint replay

```
<Isaac Sim folder>/python.sh simulator/isaac_motion.py --job JOB_DIR/job.json --out OUT_DIR --ffmpeg <ffmpeg>
```

`isaac_motion.py` moves every joint of each entry to its upper limit, to its lower limit and back, lets loose
(detachable) bodies fall under gravity, and writes one video per entry and `motion_report.json`. A joint whose
limits nobody gave is a fixed joint in the package and does not move.

## 4. A whole project

`python flow/run.py <project> system` writes `<project>/system/isaac/job/`: one entry per module (the joint replay
above) and the entry `system`, in which every module stands at its place and the joints follow the steps of the
workflow. Run `isaac_motion.py` on that job, copy the videos to `<project>/system/isaac/results/` and run `system`
again: it puts them where `project.json` names them.

What the entry `system` carries besides the joint moves, and how the script plays it:

- A joint that follows another (`mimic` in the URDF) gets no drive. Where the importer wrote no PhysX coupling the
  script applies one (`PhysxMimicJointAPI`, gearing = -multiplier) and saves it with the stage (`OUT_DIR/usd/<entry>/scene.usda`),
  so that stage opened by hand moves both jaws when the leading joint is driven. The report says for every move of a
  leader how far each follower went (`drives.mimic`).
- `waves`: a joint swings about where it stands (amplitude, frequency, phase, a ramp at both ends); an orbit is two
  such joints a quarter period apart. The script sends the position and the speed of the wave and reports the
  amplitude and frequency it measured (`drives.waves`).
- `attach`: an item goes with a body of a module (or with another item) from one time to another: it is set where
  that body stands at every step, its collision off, and left to gravity when it is let go. `expect` names where an
  item must stand after it is set down; the report gives how far off it was (`carries`).
- A drive target with an effort of the model is limited to it (`limit: "model"`); only moves and waves driven that way
  count as level `dynamic`, the rest is `kinematic` (positions only).
- Isaac Sim 6.1 writes a joint or link whose name is no identifier under another name
  (`handler travel` becomes `tn__handlertravel_qD`). The script finds a joint by its name in either form and, where
  that does not settle it, by the two bodies it connects. A joint of the job it cannot find is listed in
  `drives.not_found`, and the entry ends as `incomplete`.
- The script ends with exit code 1 when an entry failed or is incomplete (`failed_entries` in the report).

## 5. A transfer by a robot arm

An entry of the job with `arm`, `items` and `holds` (the keys are listed at the top of `isaac_motion.py`) shows an arm
carrying items between seats: the items are loose bodies on the packages' collision shapes, the arm follows the joint
values of `frames`, and at each hold the gripper closes on the item with a force limit and friction carries it. The
arm's USD files lie under `JOB_DIR/assets/` (or `--assets-root`). Check such a job first on any machine, then run it:

```
python simulator/isaac_motion.py --job JOB_DIR/job.json --selftest
<Isaac Sim folder>/python.sh simulator/isaac_motion.py --job JOB_DIR/job.json --out OUT_DIR --no-video
```

`--selftest` needs no Isaac Sim: it prints where the pads meet each item and what each hold would give if the item were
fixed to the gripper, and names problems. `--no-video` (or `--no-render`) runs the physics and writes the report
without frames. `motion_report.json` then says per hold whether the item was gripped, how far it slipped and how far
from its goal it came to rest. The pad force, the friction and the solver values are test values, not device data.

## What this does not show

The replay follows the limits in the package. Whether those match the real device is a question for a comparison
with the device itself, for example a recorded operation next to the replay. Values taken from such a comparison
go back into the package as a correction or as measured values
([../docs/workflow.md](../docs/workflow.md#after-the-rounds)).
