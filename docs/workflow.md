# The three rounds

cadtwin turns a CAD assembly into a simulation package through an interview. Around that interview we work in
three rounds. Only round 1 is an interview; rounds 0 and 2 are optional and the agent asks nothing in them.

| Round | What happens | The person | Limits we use |
|---|---|---|---|
| 0 | The agent makes or revises the CAD from one request | writes the request, may ask for changes afterwards | none |
| 1 | The agent drafts the model and asks; the answers go into the contract | answers the questionnaires | up to three questionnaires, 25 questions each, most important first |
| 2 | The agent fixes what the person points out in the result | says what to change, or goes on | two fixes, eight replies |

The server in `src/cadtwin` provides round 1 and the review page that rounds 0 and 2 look at. The CAD work of
round 0 is Python code the agent writes ([2_cad/README.md](https://github.com/SDLPARK/sdlforma/blob/main/2_cad/README.md)); no CAD program is used. The harness in
[`flow/`](https://github.com/SDLPARK/sdlforma/blob/main/flow/README.md) runs all three rounds for one module with Claude Code or Codex; the same
rounds can be run by hand with the prompts below and in [claude-code.md](claude-code.md).

When we report how accurate a package is, we score it as it stands after round 1. Round 2 is there so that a
person can finish a model, not to measure the interview.

## Round 0: a CAD from one request

Round 0 is for a device that has no CAD yet, or whose CAD differs from the real device. Its input is one of:

1. a written description (what the device is made of, what moves and how, what is taken out, the main sizes);
2. photos of the device;
3. a STEP file and photos that show what the STEP file lacks or shows wrongly.

The agent writes the CAD as Python code (`work/cad/build.py`, with `tools/cadkit.py`) and runs it: simple solids,
each object as its own part with a clear name, one assembly, millimetres, one axis pointing up. The tool runs the
code again on its own and takes the STEP only when the code gives the same parts. It asks the person nothing. Where the input gives no size it
estimates one and says so. It leaves three files:

```
<name>_revised.step        the CAD that round 1 starts from
revised_log.txt            one line per part or change: what it is, where in the input it comes from, which sizes are estimates
work/cad_revisions.json    {"up_axis": "+Z", "changes": [{"name", "change": "added" | "changed" | "removed",
                                                         "parts": [...], "note", "estimate"}]}
```

Its last message says in two or three sentences what it drew and which sizes it estimated. The person then looks
at a review page of the CAD (`rigid_build` with `revisions_path`, and with `compare_inventory_path` when an
original STEP file exists, so the changed parts get boxes) and may ask for changes as often as they like: "make
the clamp jaws 10 mm longer". Each request is carried out without a counter-question, and the page is built
again. When the person has nothing more to change, round 1 starts.

A prompt for the first case:

> You are given a written description of a laboratory device in ./input/description.txt, and no CAD of it. Make a
> CAD assembly of the device from this input as Python code (./work/cad/build.py, written with ./tools/cadkit.py,
> which saves the STEP when it is run), without asking me anything. Draw
> the fixed frame, every part that moves, the objects that stand in or on the device in use and the openings
> that things go into, each as its own simple solid with a clear English name. Take sizes and places from the
> input; where it gives none, estimate them and say so. Write the result as ./device_revised.step, one line per
> part into ./revised_log.txt, and ./work/cad_revisions.json. Then tell me in two or three sentences what you
> drew and which sizes are estimates.

If the device is meant for an existing platform, a folder of notes on that platform (sizes, interfaces, heights
the robot reaches) helps the agent more than a longer request. Give it facts, not CAD files of existing devices:
the point of the round is a new design.

## Round 1: the interview

This is the part the server is built for, described in the [README](../README.md#how-it-works) and step by step
in [claude-code.md](claude-code.md): inventory, contract draft, questionnaire, answers, apply, build. Three rules
keep it short for the person.

1. A questionnaire shows at most 25 questions, the most important first: questions about a CAD that was changed
   in round 0, then bodies, joints and limits, then dynamics. What does not fit waits for the next questionnaire.
2. Every question can be answered by looking at the review page. The server's own questions name their targets,
   and the page highlights them; a question the agent adds is one short sentence in plain words, without
   coordinates or ids, with options where possible.
3. A further questionnaire follows in two cases: the answers change the model in a way the person should confirm
   (a regrouped body, a new joint, a part cut in two, a revised CAD), or questions about bodies, joints and
   limits did not fit and were not shown yet. There are at most two of these (`round1_1`, `round1_2`), and they
   ask only about what changed and what was left over. Dynamics questions alone do not open one.

A value that was never asked stays pending. The package says so in `report.json`, and a joint whose limits
nobody gave is written as a fixed joint. On a large assembly three questionnaires can still leave joints open in
this way. The server asks about identical parts once, and an agent that groups its own questions the same way
gets further with the same number of questions.

The folders of the examples in `examples` were recorded before this naming. Their `round0` is the first
questionnaire and their `round1` the follow-up; both belong to round 1 here.

## Round 2: fixes on request

After round 1 the person opens the review page: the colours are the rigid bodies, and "Play all" moves every
joint and lifts out every detachable part. If something is wrong they say so in their own words: "the lid should
open the other way", "the rack belongs to the drawer". The agent fixes the contract with those words as evidence,
records the version with `rigid_contract`, and the page is built again. It may also correct a CAD part, by
changing the code that makes the CAD (a CAD that came as a file is loaded by that code and changed there). It asks nothing; where the person's words leave a value open, the value stays as it is.

Round 2 is optional. If the person has nothing to change, the final package is built straight away. We allow two
fixes and eight replies, so that the round stays a correction and does not become a second interview.

## After the rounds

Two more steps exist for a finished model, both through the same tools:

1. A correction, when the model was compared with the real device in the simulator and something is off. The
   person's words open one more round like round 2.
2. Measured values, for example a travel time read from a video or a force from a data sheet. They go in as
   answers to the server's own questions (`rigid_questions` with `reopen`), marked `answered_by: "measurement"` or
   `"document"`, so they stay apart from what the person said.

Neither is part of the three rounds, and we do not count them when we report time, cost or accuracy.
