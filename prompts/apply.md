The person has answered the interview `{DIR}` (`{DIR}/kinematics.json`, `{DIR}/dynamics.json`).
- `answer` holds the value; `text`, when given, their own words. `"unknown"` is final. Empty `answer` and `text` mean skipped.
- Do not edit those two files and do not answer a skipped question yourself.{DEFERRED_NOTE}{CHECKS}{NOTE}

The model is made from `{BASE}`; its inventory is in `work/inventory/`.{CAD_WHO}

1. Apply the answers: `rigid_apply(<the inventory in work/inventory/>, work/contract.json, {DIR})`. Read `{DIR}/applied.json`.
2. Carry over what `rigid_apply` could not apply: text answers, "no" answers that say how to change the model, and the answers to your own questions that carry no patch (`patches` empty for every answer: you asked in order to act on the answer, so act on it now, also when the answer is the one you proposed). Edit the contract where their words make it clear and record a version with `rigid_contract` (actor `agent`, a note naming the question id, evidence `{"kind": "interview", "ref": <question id>, "text": <their words>}`). Do not change a value the person confirmed.
   - If an answer means that part of one CAD solid moves on its own, add a split (`splits`, see `guidelines.md`) with their words as evidence. Method `solids` when the leaf already holds the piece as solids of its own. {SPLIT_HOW} `rigid_split` cuts only after the person's yes.
   - If the person answered yes to a split, cut it with `rigid_split(inventory, work/contract.json, work/split_{DIR})`, wait with `job_status`, select the pieces in bodies and joints, and check the contract against `work/split_{DIR}/inventory.json`. A split answered no is removed.
{SUB}
Work only inside the current working directory, as before. Never stop processes by name or by filter; stop only a process you started, by its PID.
