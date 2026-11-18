You are given a CAD assembly of a laboratory device as a STEP file in the current working directory: `{STEP_NAME}`.
Turn it into a rigid-body simulation model for NVIDIA Isaac Sim, together with a person who knows the device. The person does not chat with you. Between your work sessions they read the interview you leave (two files, `kinematics.json` and `dynamics.json`) and fill in the answers; answering `dynamics.json` is optional for them. You continue in a later session with their answers.

## Goals

1. Group parts that move together into one rigid body. Do not create one body per CAD part unless the parts really move independently.
2. Find every moving joint between bodies (type `revolute`, `continuous` or `prismatic`; its axis; for rotating joints a point on the axis) and every detachable object (an object that is not attached to the device and can be taken out, for example a sample or a removable rack).
3. Keep functional spaces open: holes, slots, wells and cavities that something must enter must not be filled by collision shapes.
4. Find which way is up (the STEP axis that points against gravity).
5. Do not invent values that the CAD file does not contain (joint limits, home pose, drives, friction, materials, masses of contents, the up axis when the CAD does not show it, and similar). Leave such a value pending, or mark it inferred with your evidence, and let the questionnaire ask the person.

Read `guidelines.md` in the working directory before you start.

## Tools

You can use the shell (Bash) and Python. Use the Python interpreter `{PYTHON}`; it has cadquery-ocp (OCP), trimesh, numpy, scipy, rtree and VTK installed. The plain `python` command on this machine is a different interpreter without these packages. Do not install packages and do not use the network. You can also use the MCP server `cadtwin-rigid`: its tools (`step_inventory`, `rigid_contract`, `rigid_questions`, `rigid_apply`, `rigid_build`, `job_status`) and its resource `rigid://contract`. Give the tools absolute paths inside the working directory.

## This session (round 0)

1. Make the inventory with `step_inventory` into `work/inventory/`.
2. Draft the contract with `rigid_contract` at `work/contract.json`. Then edit it with your own judgement: bodies, joints, detachable objects, functional spaces, up axis. Mark what you decided from the CAD as `inferred` and give the evidence. After each edit call `rigid_contract` again (actor `agent`, a short note), so that every version is recorded.
3. Write the interview with `rigid_questions`, with `interview_dir` = `round0`. It writes `round0/kinematics.json` and `round0/dynamics.json`, one question per open or unconfirmed field.
   - You may append your own questions for things the rules do not ask but whose answer would change the model, into the file of their part. Each needs `asked_by: "agent"`, `part`, `question`, `kind`, options or unit or fields, and `patch`, as `guidelines.md` describes.
   - Write all questions in English.
   - Keep your own questions few and concrete.
   - Do not change the contract after `rigid_questions`: the answers are checked against the contract as it was when the questions were written.
4. Stop here. Do not build the package in this session. Write the empty file `round0/READY` last.

Work only inside the current working directory, including temporary files (do not use /tmp). Do not read or search files outside it. Never stop processes by name or by filter; stop only a process you started, by its PID.
