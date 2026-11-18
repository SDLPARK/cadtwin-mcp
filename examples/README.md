# Example modules

Three small laboratory devices drawn for this project and exported as STEP. Because we designed them, the
right model is known: each module folder has its design truth next to the CAD. Each module was interviewed
once with each of three agents, and the records of those nine interviews are kept here.

| Module | Device | Truth: bodies, joints | What moves |
|---|---|---|---|
| M01 | vial cabinet | 8 bodies, 2 joints | two drawers slide out 200 mm; the insert and four vials lift out |
| M02 | hinged tube box | 15 bodies, 1 joint | the lid opens 105 degrees; the rack and twelve tubes lift out |
| M03 | syringe pump | 5 bodies, 3 joints | the pusher and the plunger slide, the clamp lever turns; the barrel lifts out |

Part names inside the STEP files are deliberately neutral (catalogue-style numbers such as `TB-51-031`), so
an agent has to read the geometry rather than the names.

## What is in a module folder

```
M01_vial-cabinet/
  M01.step                the CAD
  truth/contract.json     the design truth as a contract (bodies, joints with limits, open spaces)
  truth/grouping.json     the same as a grouping of CAD parts, for scoring
  opus/  sonnet/  gpt/    one interview each
    round0/kinematics.json, dynamics.json   the questionnaire with the answers as given
    round0/applied.json                     what rigid_apply did with each answer
    round1/...                              the follow-up, when there was one
    contract.json                           the final contract
    package/                                URDFs, scene.json, grouping.json, report.json, manifest.json
    record.json                             questions, time, cost, and the score against the truth
```

The meshes are left out to keep the repository small. `rebuild.py` makes them again from the STEP file and the
recorded contract and checks them against the recorded `manifest.json`.

## How the interviews were run

1. One person answered all interviews in October 2026. The order of the three agents was rotated from module
   to module, so that no agent always came first.
2. The agents were Claude Opus 5.5 and Claude Sonnet 5.5 (Claude Code 2.1.301) and GPT-6.1 Sol (Codex CLI
   0.164.0), all at reasoning effort `high`. Each worked in a folder that held only the STEP file and the
   server's guidelines; none of them could see the truth or another agent's result.
3. Each interview had the same three steps, given as the task texts in [protocol/](protocol): round 0 drafts
   the contract and writes the questionnaire; round 1 applies the answers and, if needed, writes one
   follow-up; round 2 applies the follow-up. The package is built after the last round.
4. The person answered the kinematics questions in a small terminal program that writes the same JSON files.
   The dynamics questions (masses, actuation) were left empty on purpose.
5. Cost is at API prices: Claude Code's own figure, and for GPT the per-request token counts times OpenAI's
   published gpt-6.1-sol prices on 28 October 2026. Round 0 includes the agent's time to read the CAD.

## Results

| Module | Agent | Bodies | Moving joints | Questions | Rounds | Answering (min) | Agent (min) | Cost (USD) | Pair F1 | Joints found | Detachable found | Made-up values | Open spaces |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M01 | Opus | 8 | 2 | 11 | 2 | n/a | 5.6 | 2.65 | 1.00 | 2/2 | 5/5 | 0 | 11/13 |
| M01 | Sonnet | 8 | 2 | 12 | 1 | 6.0 | 3.5 | 0.97 | 1.00 | 2/2 | 5/5 | 0 | 11/13 |
| M01 | GPT | 8 | 2 | 12 | 1 | 6.2 | 9.6 | 0.78 | 1.00 | 2/2 | 5/5 | 0 | 13/13 |
| M02 | Opus | 15 | 1 | 11 | 1 | 1.9 | 4.5 | 1.96 | 1.00 | 1/1 | 13/13 | 0 | 2/16 |
| M02 | Sonnet | 15 | 1 | 12 | 2 | 9.3 | 4.8 | 1.03 | 1.00 | 1/1 | 13/13 | 0 | 14/16 |
| M02 | GPT | 15 | 1 | 13 | 1 | 1.9 | 10.3 | 0.75 | 1.00 | 1/1 | 13/13 | 0 | 2/16 |
| M03 | Opus | 6 | 4 | 19 | 1 | 1.8 | 4.2 | 1.56 | 0.90 | 3/3 | 1/1 | 0 | 2/3 |
| M03 | Sonnet | 5 | 3 | 16 | 1 | 1.7 | 3.1 | 0.66 | 0.89 | 2/3 | 1/1 | 0 | 3/3 |
| M03 | GPT | 6 | 4 | 23 | 1 | 3.3 | 9.5 | 0.74 | 0.90 | 3/3 | 1/1 | 0 | 3/3 |

Questions are the round 0 kinematics questions. Answering time comes from the terminal timestamps, with any
single question counted at most five minutes. Pair F1 compares which CAD parts end up in the same body.
Open spaces probes the truth's functional spaces (drawer bays, tube holes, vial seats) against the package's
collision shapes. The same numbers are in `summary.csv`.

## Notes on individual runs

1. M01 Opus was the first interview, answered by editing the JSON files before the terminal program
   existed. Its drawer range was written as the string `"[0, 0.2]"`, which `rigid_apply` rejects, so the
   same two questions came back in round 1. There is no answering time for this run.
2. M01 GPT wrote primitive collision shapes (boxes, cylinders, boxes with cylindrical holes) for every body.
   The other runs mostly kept the default convex decomposition.
3. M02 Opus and M02 GPT produced packages that are identical file for file. Their convex decomposition closes
   most of the tube holes (2 of 16 spaces open), and in a two-second rest test in Isaac Sim the tubes are
   pushed out of their holes by up to 50 mm. Sonnet's package keeps 14 of 16 open and moves less than
   0.12 mm.
4. M03: Opus and GPT gave the lead screw its own spinning body, which the truth keeps fixed, hence six
   bodies and a pair F1 of 0.90. Sonnet kept barrel and plunger as one removable syringe, so the plunger
   joint is missing.

## Rebuild and score a result

From the repository root:

```
uv run python examples/rebuild.py M02 sonnet --score
uv run python examples/rebuild.py all
```

Each line of output names the module and agent, how many of the recorded files were rebuilt byte for byte,
and with `--score` the pair F1, joints and detachable parts against the truth. Every file comes out identical except
`scene.json`, which the current server writes with one more field than the recorded packages have (`drives`: the
drive values of each joint, empty for these modules). Line endings are ignored, so a rebuild on Linux or macOS is
compared on content. Some builds print "checks failed": those are functional
spaces the agent declared and its own collision then blocked, the same result the recorded `report.json`
lists. The rebuilt package lands in `examples/_build/` (not tracked by git) and can be imported into Isaac Sim
from there.

To try an interview yourself, copy one STEP file into an empty folder and follow
[claude-code.md](../docs/claude-code.md) or [codex.md](../docs/codex.md). Do not run the agent inside a module
folder here: it would find the recorded answers and the truth.
