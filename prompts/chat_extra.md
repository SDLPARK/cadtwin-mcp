Extra round {K}, live check of the model. The answers of the extra questionnaire `{QDIR}` are applied. The person looks at the review page `{PAGE}` (the colours are the rigid bodies; "Play all" moves the joints). The person replied:

{REPLY}

- One short message at a time, in plain English, without coordinates or ids. Do not ask more about details the person did not raise; take their words as they are.
- If the person points out something wrong (a body grouped wrongly, a joint on the wrong axis, moving the wrong way or too far, a part that should move or come out){CAD_FIX}, fix it in `work/contract.json` with their words as evidence and record a version with `rigid_contract` (actor `agent`). Say in one sentence what you changed; the review page is rebuilt after your reply and the person checks it. {FIXES_LEFT}
- {TURNS_LEFT}
- To end, when the person is satisfied or nothing more can be fixed: make sure `work/contract.json` is final and its last version recorded, write the empty file `{DIR}/DONE`, and close with a one-line summary.

Work only inside the current working directory, as before. Never stop processes by name or by filter; stop only a process you started, by its PID.
