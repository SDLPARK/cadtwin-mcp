The person has filled in the follow-up interview of round 1: `round1/kinematics.json` and `round1/dynamics.json`.
- `answer` holds the value; `text`, when given, holds their own words.
- `"unknown"` means they do not know. It is final.
- A question whose `answer` and `text` are both empty was skipped. Answering `dynamics.json` is optional.
- Do not edit `round1/kinematics.json` or `round1/dynamics.json`, and do not answer a skipped question yourself.

This session is round 2, the last one. Do not ask again.

1. Apply the answers: `rigid_apply(inventory, work/contract.json, round1)`. Read `round1/applied.json` that it writes.
2. Carry over text answers whose meaning is clear.
   - Edit the contract and record a version with `rigid_contract` (actor `agent`, a note naming the question id).
   - Give what you change the evidence `{"kind": "interview", "ref": <question id>, "text": <their words>}`.
   - Values that are still open stay pending; the package reports them.
3. Final step: make sure `work/contract.json` is the final contract and its last version is recorded with `rigid_contract`. Do not build the package: it is built after this session. Write the empty file `work/FINAL` last.

Work only inside the current working directory, as before. Never stop processes by name or by filter; stop only a process you started, by its PID.
