<p align="center">
  <img src="docs/images/banner.png" width="100%" alt="CADTwin MCP">
</p>

<p align="center"><strong>An MCP server that converts CAD assemblies (STEP) into rigid-body simulation packages for Isaac Sim,<br>with user input for information not available from CAD.</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/MCP-server-111318" alt="MCP server">
  <img src="https://img.shields.io/badge/Isaac%20Sim-6.1-76B900?logo=nvidia&logoColor=white" alt="Isaac Sim 6.1">
  <img src="https://img.shields.io/badge/agents-Claude%20Code%20%7C%20Codex-2B59E8" alt="Claude Code and Codex">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT licence">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#tools">Tools</a> ·
  <a href="#examples">Examples</a> ·
  <a href="https://github.com/SDLPARK/shape">SHAPE</a>
</p>

<p align="center">
  <img src="docs/images/m01_isaac.jpg" width="640" alt="Example module M01 in Isaac Sim">
  <br><sub>Example M01 in Isaac Sim 6.1. The 200 mm drawer travel and the loose vials come from the interview, not from the CAD.</sub>
</p>

> [!NOTE]
> CADTwin MCP is stage 3 of **[SHAPE](https://github.com/SDLPARK/shape)**. It can also process any STEP assembly independently.

## Overview

CAD geometry defines component shapes and can indicate which parts move together, but does not specify how far a drawer opens or whether a rack can be removed. CADTwin lets a coding agent define rigid bodies and joints, asks the user for information missing from CAD, and generates URDFs, meshes, collision shapes, a scene and a report of assumed values. It never passes an assumption off as an answer: a joint whose limits nobody knows gets the range the CAD geometry leaves free, marked as an assumption in the report.

```
step_inventory → rigid_contract → rigid_questions → (the person answers) → rigid_apply → rigid_build
```

## Quickstart

Windows 11, starting from a new PowerShell window on a clean PC.

**1. Install Git, uv, Claude Code and Codex CLI**, then open a new PowerShell window.

```powershell
winget install -e --id Git.Git --accept-source-agreements --accept-package-agreements; winget install -e --id astral-sh.uv
irm https://claude.ai/install.ps1 | iex
powershell -ExecutionPolicy ByPass -c "irm https://chatgpt.com/codex/install.ps1 | iex"
```

**2. Sign in to Claude Code and Codex.**

```powershell
claude auth login
codex login
```

**3. Install CADTwin MCP and connect it to both.** The last line should list `cadtwin` twice.

```powershell
git clone https://github.com/SDLPARK/cadtwin-mcp.git; cd cadtwin-mcp; uv sync --extra cad
$srv = "$PWD\.venv\Scripts\python.exe"
claude mcp add --scope user cadtwin -- $srv -u -m cadtwin.rigid.server
$cfg = "$HOME\.codex\config.toml"; New-Item -ItemType Directory -Force (Split-Path $cfg) | Out-Null
[IO.File]::AppendAllText($cfg, "`n[mcp_servers.cadtwin]`ncommand = '$srv'`nargs = ['-u', '-m', 'cadtwin.rigid.server']`nstartup_timeout_sec = 120`ntool_timeout_sec = 3600`n")
claude mcp list; codex mcp list
```

**4. Use it.** Start `claude` or `codex` in the folder that holds your STEP file and enter:

> Turn ./device.step into a rigid-body simulation package with the cadtwin MCP server. Read rigid://contract first,
> draft the contract, write the questionnaire into ./round1 and stop.

Complete `round1/kinematics.json`, then ask the agent to apply the answers and build. Other MCP clients use the same command and arguments.

## Tools

| Tool | What it does |
|---|---|
| `step_inventory` | Reads the STEP file into parts and placements |
| `rigid_contract` | Drafts and checks the contract: bodies, joints, detachable parts, open spaces |
| `rigid_questions` | Writes one question per value the CAD does not give |
| `rigid_apply` | Checks the answers and records them with the person's own words |
| `rigid_build` | Builds the package and an offline review page |
| `part_step`, `rigid_split` | Cut a solid that moves in parts, only after the person approves the cut |
| `job_status` | Follows a long job |

## Examples

Three designed devices with known answers, each interviewed using Claude Opus 5.5, Claude Sonnet 5.5 and GPT-6.1 Sol:

| | Device | What moves |
|---|---|---|
| [M01](examples/M01_vial-cabinet) | vial cabinet | two drawers; an insert and four vials lift out |
| [M02](examples/M02_hinged-tube-box) | hinged tube box | a lid; a rack and twelve tubes lift out |
| [M03](examples/M03_syringe-pump) | syringe pump | a pusher, a clamp lever and the plunger |

```bash
uv sync --extra cad --extra eval
uv run python examples/rebuild.py M01 sonnet --score
```

## Isaac Sim

Tested with Isaac Sim 6.1 (headless, Linux GPU machine). `RUN_DIR` is the folder `cadtwin-eval run MANIFEST --out RUN_DIR` wrote: packages as `<model>/<variant>/` and `metrics.jsonl`, which `collect` adds the result to (`MANIFEST`: a JSON file `{"schema": "batch_manifest.v1", "models": [{"id", "step", "contract"}]}` with paths relative to it). Copy `JOB_DIR` to the simulator machine.

```bash
uv run cadtwin-eval isaac-jobs RUN_DIR --out JOB_DIR                        # job.json, the packages, run.sh
ISAAC_SIM_ROOT=<Isaac Sim folder> bash JOB_DIR/run.sh RESULT_DIR            # rest test: bodies, joints, drift
uv run cadtwin-eval collect RUN_DIR --isaac RESULT.json                     # read the result back
<Isaac Sim folder>/python.sh simulator/isaac_motion.py --job JOB_DIR/job.json --out OUT_DIR --ffmpeg <ffmpeg>   # joint replay, one video per entry
```

In an entry where a robot arm carries items (`arm`, `items`, `holds`), an item leaves a body it was pushed into slowly (0.05 m/s) only while the gripper holds it, from 1 s before its hold to 1 s after; at any other time it leaves it as fast as a module's body (0.5 m/s), so a part that presses on a lying item pushes it with the force its drive allows. Runners before 2026-11-30 used the slow value for every item at every time, which kept such a contact to about mass × 0.05 m/s × steps per second for each contact point: rows where a module presses on or holds a lying item read differently from runs made with them (`depenetration` in `motion_report.json`).

## Limitations

Answers are used as provided, so incorrect signs or units become apparent only when a joint moves. Convex decomposition can close small holes; specify important openings so the build can check them. Packages retain `isaac_runtime_tested: false` until tested in Isaac Sim.

## Citation

```bibtex
@software{cadtwin_mcp_2026,
  title  = {CADTwin MCP: from CAD assemblies to rigid-body simulation assets by asking what the CAD cannot tell},
  author = {{SHAPE contributors}},
  year   = {2026},
  url    = {https://github.com/SDLPARK/cadtwin-mcp}
}
```

## License

MIT licence ([LICENSE](LICENSE)). Third-party software retains its own licence.
