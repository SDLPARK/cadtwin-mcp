The person has filled in the interview of round 0: `round0/kinematics.json` and `round0/dynamics.json`.
- `answer` holds the value; `text`, when given, holds their own words.
- `"unknown"` means they do not know. It is final: it is not asked again.
- A question whose `answer` and `text` are both empty was skipped. Answering `dynamics.json` is optional, so many of its questions may be empty.
- Do not edit `round0/kinematics.json` or `round0/dynamics.json`, and do not answer a skipped question yourself: its value stays as it is in the contract.

This session is round 1.

1. Apply the answers: `rigid_apply(inventory, work/contract.json, round0)`. Read `round0/applied.json` that it writes.
2. Carry over what `rigid_apply` could not apply by itself: text answers, and "no" answers that tell you how to change the model.
   - Where the person's words make the change clear, edit the contract and record a version with `rigid_contract` (actor `agent`, a note naming the question id). Give what you change the evidence `{"kind": "interview", "ref": <question id>, "text": <their words>}`.
   - Do not change a value the person confirmed, unless a later answer of theirs says so.
3. Decide whether the one follow-up interview is needed. It is needed if `applied.json` lists `follow_up` items, if you made new bodies or joints from the answers, or if a text or "no" answer is unclear to you.
   - If it is needed: call `rigid_questions` with `interview_dir` = `round1` and `follow_up_path` = `round0/applied.json`. You may add questions of your own only with `"follow_up_of"` = the id of an applied text answer or "no" answer of round 0 and `"reason": "unclear"`, in English, into the file of their part.
   - If the two files in `round1` then hold at least one question, stop here and write the empty file `round1/READY` last.
   - If they hold none, or if no follow-up is needed, go to step 4.
   - This is the only follow-up: there is no interview after round 1.
4. Final step (only when you do not stop at step 3): make sure `work/contract.json` is the final contract and its last version is recorded with `rigid_contract`. Do not build the package: it is built after this session. Write the empty file `work/FINAL` last.

Work only inside the current working directory, as before. Never stop processes by name or by filter; stop only a process you started, by its PID.
