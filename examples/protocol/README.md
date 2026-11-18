# Interview protocol

The texts the agents were given in the fifteen recorded interviews.

| File | Given when |
|---|---|
| `guidelines.md` | Copied into the agent's working folder before round 0. It is the server's own instructions, the contract schema and [docs/rigid_questions.md](../../docs/rigid_questions.md) put together, so it can be rebuilt from the repository and is identical to what the agents read. |
| `round0.md` | Session 1: make the inventory, draft and edit the contract, write the questionnaire, stop. `{STEP_NAME}` was the module's STEP file and `{PYTHON}` the path of the environment's interpreter. |
| `round1.md` | Session 2, after the person answered: apply the answers, carry over text answers, write at most one follow-up, or finish. |
| `round2.md` | Session 3, only when there was a follow-up: apply it and finish. |

Between the sessions the person answered the questionnaire; the agent never talked to them directly. The
package was built by the tool after the last session, with `rigid_build`, so the agents' time does not include
the build. Rounds 1 and 2 resumed the round 0 conversation (Claude Code `--resume`, Codex `exec resume`).

Each agent ran with the server registered under the name `cadtwin-rigid`, in a folder that held only the STEP
file and `guidelines.md`. File tools were limited to that folder and every session was checked afterwards for
reads outside it.
