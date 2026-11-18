# Using cadtwin with Claude Code

This page goes through one complete session of the interview (round 1 of the [three rounds](workflow.md)):
register the server, let Claude draft the model and the questions, answer them, and build the package. The example module M01 (a cabinet with two drawers) is used
throughout; any STEP file works the same way.

## 1. Register the server

Install the environment first (`uv sync --extra cad` in the `cadtwin` folder of the repository). Then add the server to Claude Code.
The part after `--` is the command Claude Code starts; it is passed on untouched.

Windows:

```
claude mcp add --transport stdio cadtwin -- C:/path/to/cadtwin-mcp/.venv/Scripts/python.exe -u -m cadtwin.rigid.server
```

Linux or macOS:

```
claude mcp add --transport stdio cadtwin -- /path/to/cadtwin-mcp/.venv/bin/python -u -m cadtwin.rigid.server
```

This adds the server for you in the current project. Add `--scope user` to have it in every project, or put it
in a `.mcp.json` file at the project root to share it with everyone who uses the folder:

```json
{
  "mcpServers": {
    "cadtwin": {
      "type": "stdio",
      "command": "C:/path/to/cadtwin-mcp/.venv/Scripts/python.exe",
      "args": ["-u", "-m", "cadtwin.rigid.server"],
      "env": {"CADTWIN_COACD_WORKERS": "2"}
    }
  }
}
```

Inside Claude Code, `/mcp` shows whether the server is connected. Loading OpenCASCADE takes a few seconds the
first time; if the server times out while starting, raise the startup limit (milliseconds), for example
`MCP_TIMEOUT=60000 claude`, or in PowerShell `$env:MCP_TIMEOUT = "60000"; claude`.

`CADTWIN_COACD_WORKERS` sets how many convex decompositions run at once. Each can take about 1 GB for a large
part, so lower it on a machine with little memory. The other settings are listed in
[reference.md](reference.md#environment-variables).

## 2. Start in an empty folder

Make a new folder and copy only the STEP file into it:

```
mkdir m01-session
copy examples\M01_vial-cabinet\M01.step m01-session\
```

Do not start Claude Code inside `examples/M01_vial-cabinet/` itself. The recorded answers and the
design truth sit next to the STEP file there, and an agent that reads them is no longer working from the CAD
alone.

## 3. The draft and the questions

Open Claude Code in the new folder and ask for the questionnaire:

> Turn ./M01.step into a rigid-body simulation package for Isaac Sim with the cadtwin MCP server. Read the
> resource rigid://contract first. Make the inventory in ./work/inventory, draft the contract at
> ./work/contract.json and edit it with your own judgement, then write the questionnaire into ./round1 with
> rigid_questions. Stop after that and tell me what you are unsure about.

Claude calls `step_inventory` (a background job; it polls `job_status`), `rigid_contract` for the draft, edits
the contract with its own reading of the geometry, records each edit, and calls `rigid_questions`. The result
is two files in `round1/`. A typical question from `kinematics.json`:

```json
{
 "id": "joints[drawer_upper_slide+1].limits",
 "kind": "numbers",
 "question": "What are the lower and upper limits of each of these 2 joints (drawer_upper_slide, drawer_lower_slide), measured from the CAD pose? Positive slides along axis [0, -1, 0].",
 "unit": "m",
 "current": {"value": [null, null], "status": "pending"},
 "answer": null,
 "text": ""
}
```

`current` shows what the contract holds now: `inferred` means the agent decided it from the CAD and wants a
confirmation, `pending` means nobody knows yet.

## 4. Answer

You can edit the files yourself: put the value in `answer` (here `[0, 0.2]`) and, if you like, your own words in
`text`. Write `"unknown"` when you do not know; it is kept as unknown and not asked again. Leave both empty to
skip a question. `dynamics.json` (masses, actuation) is optional.

Or let Claude ask you:

> Go through the questions in round1/kinematics.json with me one at a time. Write my answer into `answer` and
> my own words into `text`. Do not answer anything yourself.

Either way the answers end up in the same two files. Numbers are plain JSON numbers in the unit the question
names (metres, radians, kilograms); a string such as `"[0, 0.2]"` is rejected.

## 5. Apply and build

> I have answered round1. Apply the answers with rigid_apply and read round1/applied.json. If it lists
> follow-ups, or one of my text answers needs a change you are not sure about, write one follow-up
> questionnaire into ./round1_1 and stop. Otherwise build the package into ./build with rigid_build.

`rigid_apply` checks each answer, writes the valid ones into the contract with your words as evidence, and
lists anything it could not apply under `follow_up` (a value outside a range, a "no" to a body or joint that
needs regrouping). The server writes a follow-up at most once. When the build finishes, look at:

1. `build/contract/report.json`: `pending` (values still unknown), `assumptions` (values the tool filled in,
   such as the default density), `issues` and `checks_failed`.
2. `build/contract/review/review.html`: open it in a browser. Click a body to select it, move the joint
   sliders, and press Play all to see each joint and each detachable part move.

The URDF files, meshes and `scene.json` in `build/contract/` are what you import into Isaac Sim.

## Running without a chat

For scripted runs, give the prompt to `claude -p` with an explicit MCP configuration and the tools allowed
up front, so no approval is needed during the run:

```
claude -p "<the first prompt above>" --mcp-config cadtwin.mcp.json --strict-mcp-config \
  --allowedTools "Read Write Edit Glob Grep Bash mcp__cadtwin"
```

`cadtwin.mcp.json` holds the same `mcpServers` block as the `.mcp.json` above. For the next step, resume the
same session with `--resume <session id>` so Claude keeps what it learned while drafting. The interviews in
`examples` were run this way with Claude Code 2.1.301 at effort `high`; the exact task texts are in
[examples/protocol](../examples/protocol).
