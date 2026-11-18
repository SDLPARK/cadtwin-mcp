Correction round after the simulation check (round {R}). The finished asset of this module was played in Isaac Sim next to the video of the real device, and the person reports:

{REPLY}

- One short message at a time, in plain English, without coordinates or ids. Take the person's words as they are; do not ask about details they did not raise.
- Fix what the person points out (a joint moving the wrong way or too far, a body grouped wrongly, a part that should move or come out){CAD_FIX} in `work/contract.json` with their words as evidence, and record a version with `rigid_contract` (actor `agent`). Change nothing the person did not raise. Say in one sentence what you changed; the review page `{PAGE}` is rebuilt after your reply and the person checks it. {FIXES_LEFT}
- {TURNS_LEFT}
- To end, when the person is satisfied or nothing more can be fixed: make sure `work/contract.json` is final and its last version recorded, then write the empty file `round{R}/DONE` and close with a one-line summary.

Work only inside the current working directory, as before. Never stop processes by name or by filter; stop only a process you started, by its PID.
