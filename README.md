<p align="center">
  <img src="docs/images/banner.png" width="100%" alt="CADTwin MCP">
</p>

<p align="center"><strong>An MCP server that turns a CAD assembly (STEP) into a rigid-body simulation package for Isaac Sim,<br>by asking the person what the CAD cannot tell.</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/MCP-server-1C1B18" alt="MCP server">
  <img src="https://img.shields.io/badge/Isaac%20Sim-6.1-76B900?logo=nvidia&logoColor=white" alt="Isaac Sim 6.1">
  <img src="https://img.shields.io/badge/agents-Claude%20Code%20%7C%20Codex-E0582A" alt="Claude Code and Codex">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT licence">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#tools">Tools</a> ·
  <a href="#examples">Examples</a> ·
  <a href="docs/reference.md">Reference</a> ·
  <a href="https://github.com/SDLPARK/sdlforge">SDLForge</a>
</p>

<p align="center">
  <img src="docs/images/m01_isaac.jpg" width="640" alt="Example module M01 in Isaac Sim: the lower drawer pulled to its 200 mm limit and one vial lifted out">
  <br><sub>Example module M01 in Isaac Sim 6.1. The 200 mm drawer travel and the loose vials come from the interview, not from the CAD.</sub>
</p>

> [!NOTE]
> CADTwin MCP is the third stage of **[SDLForge](https://github.com/SDLPARK/sdlforge)**, an agentic workflow that takes a
> self-driving lab from a written description through concept and CAD to tested simulation assets. It also works on its
> own, on any STEP assembly.

## Why

A CAD file fixes the shapes, but not the simulation. Which parts move together can usually be read from the
geometry. How far a drawer may open, where a lid stops, or whether a rack is lifted out depends on what the device
is used for, and no amount of geometry tells you that. CADTwin keeps such values open, turns them into questions
for the person who knows the device, and keeps the answers next to the model.

The server is driven by a coding agent such as Claude Code or Codex. The agent reads the CAD, drafts a rigid-body
contract and writes a questionnaire; the person answers it; the agent applies the answers and builds the package:
URDF files, meshes, a scene description, a report that lists everything still assumed, and an offline review page.

## How it works

```
STEP file
  step_inventory    -> inventory.json         parts, placements, one BREP per part
  rigid_contract    -> contract.json          bodies, joints, detachable parts, open spaces, up axis
  rigid_questions   -> kinematics.json        one question per open or unconfirmed field
                       dynamics.json          (masses, actuation; optional)
  the person answers, in the files or through the agent
  rigid_apply       -> contract.json          answers checked and recorded with the person's own words
                       applied.json           what was applied, what was rejected and needs a follow-up
  rigid_build       -> package/               URDFs, meshes, scene.json, report.json, review/review.html
```

Every body, joint and the up axis in the contract carries a status (`confirmed`, `inferred` or `pending`) and the
evidence for it. Values the CAD does not contain, such as joint limits, start positions, masses, actuation and the up
axis, stay empty until someone answers. "unknown" is a valid answer and stays unknown: a moving joint whose limits
nobody knows is written as a fixed joint and listed in the report, rather than given limits that look plausible.
Identical parts are asked about once. The server never asks the person anything itself, never fills in a value on its
own and never touches the STEP file.

## Quickstart

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything else is pinned in `uv.lock`.

```bash
git clone https://github.com/SDLPARK/cadtwin-mcp.git
cd cadtwin-mcp
uv sync --extra cad --extra eval --extra dev
uv run pytest -q
```

The `cad` extra brings OpenCASCADE (through cadquery-ocp), trimesh, rtree and CoACD, which the server needs. `eval`
and `dev` are for the evaluation tools and the tests.

<details open>
<summary><b>Claude Code</b></summary>

```bash
claude mcp add --transport stdio cadtwin -- /path/to/cadtwin-mcp/.venv/bin/python -u -m cadtwin.rigid.server
# Windows: C:/path/to/cadtwin-mcp/.venv/Scripts/python.exe
```

Then open Claude Code in an empty folder that holds your STEP file and ask, for example:

> Turn ./device.step into a rigid-body simulation package with the cadtwin MCP server. Read the resource
> rigid://contract first. Draft the contract, write the questionnaire into ./round1, and stop there.

Answer the questions in `round1/kinematics.json` (or ask Claude to go through them with you one by one), then ask it
to apply the answers and build. [docs/claude-code.md](docs/claude-code.md) walks through a complete session.
</details>

<details>
<summary><b>Codex</b></summary>

```toml
# ~/.codex/config.toml
[mcp_servers.cadtwin]
command = "/path/to/cadtwin-mcp/.venv/bin/python"
args = ["-u", "-m", "cadtwin.rigid.server"]
startup_timeout_sec = 120
```

or `codex mcp add cadtwin -- /path/to/cadtwin-mcp/.venv/bin/python -u -m cadtwin.rigid.server`. The same prompt
works. [docs/codex.md](docs/codex.md) covers unattended runs with `codex exec`, tool approval and the Windows sandbox.
</details>

<details>
<summary><b>Any other MCP client</b></summary>

```json
{
  "mcpServers": {
    "cadtwin": {
      "command": "/path/to/cadtwin-mcp/.venv/bin/python",
      "args": ["-u", "-m", "cadtwin.rigid.server"]
    }
  }
}
```
</details>

## Tools

| Tool | What it does |
|---|---|
| `step_inventory` | STEP → `inventory.json` (parts, placed occurrences, world matrices, metres) and one BREP per part; a background job |
| `job_status` | State of a background job: queued, running, succeeded or failed, with stage, time and memory |
| `rigid_contract` | Writes a draft contract if there is none, checks it and records a version whenever it changes |
| `rigid_questions` | One question per unknown or unconfirmed field, in `kinematics.json` and `dynamics.json` |
| `rigid_apply` | Checks every answer, applies the valid ones as one human version and lists what needs a follow-up |
| `part_step` | One part as a millimetre STEP file, to cut a piece from it with code |
| `rigid_split` | Cuts a solid the person said moves in parts, only after the person approved the drawn cut |
| `rigid_build` | The package: URDFs, meshes, collision shapes, `scene.json`, `report.json` and the review page |

The contract format is the resource `rigid://contract`. Arguments, file formats and the evaluation CLI
`cadtwin-eval` are in [docs/reference.md](docs/reference.md); the questionnaire rules in
[docs/rigid_questions.md](docs/rigid_questions.md).

## Examples

`examples/` holds three small laboratory devices we designed ourselves, so that the right answer is known, together
with nine real interviews: each module was interviewed once with Claude Opus 5.5, Claude Sonnet 5.5 and GPT-6.1 Sol,
and one person answered all of them.

| Module | Device | What moves | Truth |
|---|---|---|---|
| [M01](examples/M01_vial-cabinet) | vial cabinet | two sliding drawers; a removable insert and four vials | 8 bodies, 2 joints |
| [M02](examples/M02_hinged-tube-box) | hinged tube box | a lid on a hinge; a removable rack and twelve tubes | 15 bodies, 1 joint |
| [M03](examples/M03_syringe-pump) | syringe pump | a pusher, a clamp lever and the plunger; a removable barrel | 5 bodies, 3 joints |

Meshes are not stored; rebuild any result from the STEP file and its recorded contract and compare it file by file:

```bash
uv run python examples/rebuild.py M01 sonnet --score
uv run python examples/rebuild.py all
```

The results table and the notes on each run are in [examples/README.md](examples/README.md).

## Repository layout

```
src/cadtwin/        the MCP server (cadtwin.rigid) and its job runner
eval/cadtwin_eval/  evaluation tools: scoring against a truth, batch runs, Isaac Sim packaging, review videos
simulator/          Isaac Sim scripts: import a package and replay its motions
prompts/            the task texts the SDLForge runner gives the agent in each round
docs/               reference, questionnaire rules, the rounds, guides for Claude Code and Codex
tests/, eval/tests/ offline tests (pytest)
examples/           three modules with their design truth and recorded interviews
```

## Status and known limits

The server and the evaluation tools pass their offline tests. Every package says `isaac_runtime_tested: false` until
it has been stepped in the simulator; the evaluation bench (`cadtwin-eval isaac-jobs`) imports packages into Isaac
Sim 6.1 and steps them at rest. Things we know about:

1. Answers go into the package as given. A range typed with the wrong sign, or 200 meant as millimetres but entered
   in metres, passes every check and only shows when the joint moves.
2. A body answered "not detachable" is fixed to the world, not to the moving body it sits on. A rack screwed into a
   drawer should be grouped into the drawer instead.
3. A start position other than the CAD pose moves the joint but leaves loose parts where the CAD has them.
4. Convex decomposition can close small holes. Declare the openings that matter as `void` functional spaces so the
   build checks them, or give that body primitive collision shapes.

Developed and tested on Windows 11; Isaac Sim runs on a separate Linux GPU machine.

## Citation

A paper is in preparation. Until then, please cite the software:

```bibtex
@software{cadtwin_mcp_2026,
  title  = {CADTwin MCP: from CAD assemblies to rigid-body simulation assets by asking what the CAD cannot tell},
  author = {{SDLForge contributors}},
  year   = {2026},
  url    = {https://github.com/SDLPARK/cadtwin-mcp}
}
```

## License

MIT, see [LICENSE](LICENSE). Third-party software keeps its own licence; the list is in
[docs/reference.md](docs/reference.md#third-party-software).
