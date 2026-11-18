Extra round {K}. The interview has ended, but {N} questions were never shown to the person: a questionnaire shows at most {CAP}. `{REMAINING}` lists them as they were written for `{LAST}`. Questions pushed to the end are the least important ones, so the person should see as few of them as possible.

The model is made from `{BASE}`; its inventory is in `work/inventory/` and the contract is `work/contract.json`. The person's earlier answers are in `round*/kinematics.json` and `round*/dynamics.json` (applied in `round*/applied.json`) and in the live checks (`round*/chat.txt`).

1. Write the questions the current contract still raises with `rigid_questions`, `interview_dir` = `{DIR}`, without `follow_up_path`. Do not change `work/contract.json` or the CAD in this session.
2. Make that questionnaire as short as you can, by editing `{DIR}/kinematics.json` and `{DIR}/dynamics.json`:
   - Merge repeated questions: questions that ask the same about many alike bodies or joints (for example the same hinge on many identical levers) become one question of your own (`asked_by: "agent"`, as `guidelines.md` describes, with a `patch`; the patch may keep the answer under `/draft_notes/`), for example "Do all the levers turn like lever 1?". Give it `covers` (the ids of the questions it stands for) and `targets`, and remove those questions.
   - Remove a question that the person's earlier answers already settle beyond doubt.
   - Never put in a value the person did not give: a value nobody answered stays pending, and its question stays (alone or covered by a merged question).
   - Each question is one short sentence in plain English that the person can answer on the review page, without coordinates or ids.
3. Write `{DIR}/compressed.json`: `{"written": <questions rigid_questions wrote>, "kept": <questions left>, "merged": [{"id": <your question id>, "covers": [<question ids>]}], "dropped": [{"id": <question id>, "settled_by": <the earlier question id or live check>, "words": <the person's words>}]}`.
4. Stop here. The tool counts the questions, asks the person whether to go on and builds the review page; do not build a package or page, cut the questionnaire or write other files into `{DIR}/` yourself. Write the empty file `{DIR}/READY` last, also when no question is left.

Work only inside the current working directory, as before. Never stop processes by name or by filter; stop only a process you started, by its PID.
