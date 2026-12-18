<p align="center">
  <img src="docs/images/banner.png" width="100%" alt="CADTwin MCP">
</p>

<p align="center"><strong>An MCP server that turns CAD assemblies (STEP) into rigid-body simulation packages for Isaac Sim, asking the user for what the CAD does not give.</strong></p>

<p align="center">
  <img src="docs/images/m01_isaac.jpg" width="640" alt="Example module M01 in Isaac Sim">
</p>

CADTwin MCP is stage 3 of [SHAPE](https://github.com/SDLPARK/shape) and also works on any STEP assembly.

```
step_inventory -> rigid_contract -> rigid_questions -> (user answers) -> rigid_apply -> rigid_build
```

## Install

Windows 11, PowerShell:

```powershell
winget install -e --id Git.Git --accept-source-agreements --accept-package-agreements; winget install -e --id astral-sh.uv
irm https://claude.ai/install.ps1 | iex
powershell -ExecutionPolicy ByPass -c "irm https://chatgpt.com/codex/install.ps1 | iex"
```

In a new PowerShell window (the last line lists `cadtwin` twice):

```powershell
claude auth login; codex login
git clone https://github.com/SDLPARK/cadtwin-mcp.git; cd cadtwin-mcp; uv sync --extra cad
$srv = "$PWD\.venv\Scripts\python.exe"
claude mcp add --scope user cadtwin -- $srv -u -m cadtwin.rigid.server
$cfg = "$HOME\.codex\config.toml"; New-Item -ItemType Directory -Force (Split-Path $cfg) | Out-Null
[IO.File]::AppendAllText($cfg, "`n[mcp_servers.cadtwin]`ncommand = '$srv'`nargs = ['-u', '-m', 'cadtwin.rigid.server']`nstartup_timeout_sec = 120`ntool_timeout_sec = 3600`n")
claude mcp list; codex mcp list
```

## Use

Start `claude` or `codex` in the folder with your STEP file and enter:

> Turn ./device.step into a rigid-body simulation package with the cadtwin MCP server. Read rigid://contract first,
> draft the contract, write the questionnaire into ./round1 and stop.

Fill in `round1/kinematics.json`, then ask the agent to apply the answers and build.

| Tool | Does |
|---|---|
| `step_inventory` | parts and placements of the STEP file |
| `rigid_contract` | bodies, joints, detachable parts, open spaces |
| `rigid_questions` | one question per value the CAD does not give |
| `rigid_apply` | checks and records the answers |
| `rigid_build` | package and offline review page |
| `part_step`, `rigid_split` | cut a solid that moves in parts, after the user approves |
| `job_status` | follows a long job |

## Examples

| | Device | Moves |
|---|---|---|
| [M01](examples/M01_vial-cabinet) | vial cabinet | two drawers; an insert and four vials lift out |
| [M02](examples/M02_hinged-tube-box) | hinged tube box | a lid; a rack and twelve tubes lift out |
| [M03](examples/M03_syringe-pump) | syringe pump | a pusher, a clamp lever and the plunger |

```bash
uv sync --extra cad --extra eval
uv run python examples/rebuild.py M01 sonnet --score
```

## Isaac Sim

Isaac Sim 6.1, headless Linux GPU machine. `RUN_DIR` is the output of `cadtwin-eval run MANIFEST --out RUN_DIR` (`MANIFEST`: `{"schema": "batch_manifest.v1", "models": [{"id", "step", "contract"}]}`, paths relative to it).

```bash
uv run cadtwin-eval isaac-jobs RUN_DIR --out JOB_DIR
ISAAC_SIM_ROOT=<Isaac Sim folder> bash JOB_DIR/run.sh RESULT_DIR
uv run cadtwin-eval collect RUN_DIR --isaac RESULT.json
<Isaac Sim folder>/python.sh simulator/isaac_motion.py --job JOB_DIR/job.json --out OUT_DIR --ffmpeg <ffmpeg>
```

## Citation

S. Park, H.-G. Lee, Y. Oh, J. Han and D.-H. Seo, SHAPE: An Agentic Framework for Intent-Guided Hardware Design with Simulation-Based Evaluation and Refinement for Self-Driving Laboratories, manuscript submitted.

## License

PolyForm Noncommercial 1.0.0 ([LICENSE](LICENSE)): free for research, teaching and other noncommercial use. Commercial use needs a separate licence: write to 13park@kaist.ac.kr. Releases up to the tag `paper-submission` stay under the MIT licence they came with. Third-party software keeps its own licence.
