"""The rigid MCP server, in memory and over a real stdio transport."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from fixtures import write_hinged_box

from cadtwin.jsonio import read_json, write_json
from cadtwin.rigid.server import mcp

TOOLS = ["job_status", "part_step", "rigid_apply", "rigid_build", "rigid_contract", "rigid_questions", "rigid_split",
         "step_inventory"]


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("CADTWIN_STATE_DIR", str(tmp_path / "state"))


async def finished(client, job_id, timeout=180):
    for _ in range(int(timeout / 0.25)):
        status = (await client.call_tool("job_status", {"job_id": job_id})).data
        if status["status"] in ("succeeded", "failed"):
            return status
        await asyncio.sleep(0.25)
    raise AssertionError(f"job {job_id} did not finish")


async def test_tools_and_resource_listing():
    async with Client(mcp) as client:
        assert client.initialize_result.instructions.startswith("cadtwin-rigid")
        tools = sorted(t.name for t in await client.list_tools())
        assert tools == TOOLS
        schema = json.loads((await client.read_resource("rigid://contract"))[0].text)
        assert schema["schema"] == "rigid_contract.v2" and schema["example"]["joints"]


async def test_relative_paths_are_refused(tmp_path):
    async with Client(mcp) as client:
        arguments = {"step_path": "box.step", "output_dir": "out"}
        result = (await client.call_tool("step_inventory", arguments)).data
        assert result["status"] == "failed" and "absolute" in result["error"]["message"]


async def test_inventory_contract_build_round_trip(tmp_path):
    step = write_hinged_box(tmp_path / "box.step")
    async with Client(mcp) as client:
        job = (await client.call_tool("step_inventory", {"step_path": str(step),
                                                          "output_dir": str(tmp_path / "inv")})).data
        done = await finished(client, job["job_id"])
        assert done["status"] == "succeeded", done
        inventory = done["result"]["inventory_path"]
        assert done["result"]["summary"]["leaf_occurrences"] == 8
        contract_path = tmp_path / "contract.json"
        drafted = (await client.call_tool("rigid_contract", {"inventory_path": inventory,
                                                              "contract_path": str(contract_path)})).data
        assert drafted["drafted"] and drafted["status"] == "ok" and drafted["version"] == 1
        assert drafted["bodies"]["base"]["leaves"] == 8 and drafted["summary"]["pending"] == ["up_axis"]
        paths = {"inventory_path": inventory, "contract_path": str(contract_path),
                 "interview_dir": str(tmp_path / "interview")}
        asked = (await client.call_tool("rigid_questions", paths)).data
        assert asked["status"] == "ok" and (asked["kinematics"], asked["dynamics"]) == (3, 1)
        given = (("kinematics", {"up_axis": "+Z"}), ("dynamics", {"defaults.density_kg_m3": "steel"}))
        for part, answers in given:
            data = read_json(tmp_path / "interview" / f"{part}.json")
            for row in data["questions"]:
                if row["id"] in answers:
                    row.update(answer=answers[row["id"]], text=f"the user said {answers[row['id']]}")
            write_json(tmp_path / "interview" / f"{part}.json", data)
        applied = (await client.call_tool("rigid_apply", paths)).data
        assert (applied["status"], applied["applied"], applied["rejected"]) == ("ok", 1, 1)
        assert applied["skipped"] == 2
        assert applied["version"] == 2 and applied["follow_up"] == 1
        answers = read_json(tmp_path / "interview" / "applied.json")["answers"]
        assert answers[-1]["reason"] == "answer must be a finite number"
        again = (await client.call_tool("rigid_questions", {
            **paths, "interview_dir": str(tmp_path / "followup"),
            "follow_up_path": str(tmp_path / "interview" / "applied.json")})).data
        assert (again["round"], again["kinematics"], again["dynamics"]) == (1, 0, 1)
        job = (await client.call_tool("rigid_build", {"inventory_path": inventory,
                                                       "contract_path": str(contract_path),
                                                       "output_dir": str(tmp_path / "pkg"),
                                                       "review": False})).data
        done = await finished(client, job["job_id"])
        assert done["status"] == "succeeded", done
        assert list(done["result"]) == ["contract"] and done["result"]["contract"]["counts"]["bodies"] == 1
        assert done["result"]["contract"]["isaac_runtime_tested"] is False
        history = read_json(tmp_path / "pkg" / "contract" / "report.json")["contract"]["history"]
        assert (history["versions"], history["questions"], history["human_versions"]) == (2, 2, 1)


def test_stdio_inventory_status_then_contract_draft(tmp_path):
    async def run():
        transport = StdioTransport(command=sys.executable, args=["-u", "-m", "cadtwin.rigid.server"],
                                   env={**os.environ, "CADTWIN_STATE_DIR": str(tmp_path / "state")},
                                   keep_alive=False)
        async with Client(transport, timeout=60) as client:
            names = sorted(t.name for t in await client.list_tools())
            step = write_hinged_box(tmp_path / "box.step")
            job = (await client.call_tool("step_inventory", {"step_path": str(step),
                                                              "output_dir": str(tmp_path / "inv")})).data
            done = await finished(client, job["job_id"])
            drafted = (await client.call_tool("rigid_contract", {
                "inventory_path": done["result"]["inventory_path"],
                "contract_path": str(tmp_path / "contract.json"), "note": "initial draft"})).data
            return names, done, drafted

    names, done, drafted = asyncio.run(run())
    assert names == TOOLS
    assert done["status"] == "succeeded"
    assert Path(done["result"]["inventory_path"]).is_file()
    assert drafted["status"] == "ok" and drafted["drafted"] and (tmp_path / "contract.json").is_file()
