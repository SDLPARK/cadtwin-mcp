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
  <a href="docs/reference.md">Reference</a> ·
  <a href="https://github.com/SDLPARK/sdlforge">SDLForge</a>
</p>

<p align="center">
  <img src="docs/images/m01_isaac.jpg" width="640" alt="Example module M01 in Isaac Sim">
  <br><sub>Example M01 in Isaac Sim 6.1. The 200 mm drawer travel and the loose vials come from the interview, not from the CAD.</sub>
</p>

> [!NOTE]
> CADTwin MCP is stage 3 of **[SDLForge](https://github.com/SDLPARK/sdlforge)**. It can also process any STEP assembly independently.

## Overview

CAD geometry defines component shapes and can indicate which parts move together, but does not specify how far a drawer opens or whether a rack can be removed. CADTwin lets a coding agent define rigid bodies and joints, asks the user for information missing from CAD, and generates URDFs, meshes, collision shapes, a scene and a report of assumed values. It does not assign unknown values automatically: a joint with an unknown motion limit remains fixed.

```
step_inventory → rigid_contract → rigid_questions → (the person answers) → rigid_apply → rigid_build
```

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/SDLPARK/cadtwin-mcp.git
cd cadtwin-mcp
uv sync --extra cad
claude mcp add --transport stdio cadtwin -- $PWD/.venv/bin/python -u -m cadtwin.rigid.server   # Windows: .venv/Scripts/python.exe
```

In Claude Code, open the folder containing your STEP file and enter:

> Turn ./device.step into a rigid-body simulation package with the cadtwin MCP server. Read rigid://contract first,
> draft the contract, write the questionnaire into ./round1 and stop.

Complete `round1/kinematics.json`, then ask Claude to apply the answers and build. See [docs/claude-code.md](docs/claude-code.md) for a full example.

<details>
<summary>Codex and other MCP clients</summary>

```toml
# ~/.codex/config.toml
[mcp_servers.cadtwin]
command = "/path/to/cadtwin-mcp/.venv/bin/python"
args = ["-u", "-m", "cadtwin.rigid.server"]
startup_timeout_sec = 120
```

Other clients use the same command and arguments in their `mcpServers` entry. See [docs/codex.md](docs/codex.md).
</details>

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

See [docs/reference.md](docs/reference.md) for arguments, file formats and the evaluation CLI.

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

Results and notes for each run: [examples/README.md](examples/README.md).

## Limitations

Answers are used as provided, so incorrect signs or units become apparent only when a joint moves. Convex decomposition can close small holes; specify important openings so the build can check them. Packages retain `isaac_runtime_tested: false` until tested in Isaac Sim. See [docs/reference.md](docs/reference.md).

## Citation

```bibtex
@software{cadtwin_mcp_2026,
  title  = {CADTwin MCP: from CAD assemblies to rigid-body simulation assets by asking what the CAD cannot tell},
  author = {{SDLForge contributors}},
  year   = {2026},
  url    = {https://github.com/SDLPARK/cadtwin-mcp}
}
```

## License

MIT licence ([LICENSE](LICENSE)). Third-party software retains its own licence.
