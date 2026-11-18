# Using cadtwin with Codex

The workflow is the same as in [claude-code.md](claude-code.md): an inventory, a drafted contract, a
questionnaire, your answers, then the build. This page only covers what is different in Codex.

## 1. Register the server

With the CLI:

```
codex mcp add cadtwin -- C:/path/to/cadtwin-mcp/.venv/Scripts/python.exe -u -m cadtwin.rigid.server
```

This writes an entry to `~/.codex/config.toml`. You can also write it yourself and add the timeouts we use:

```toml
[mcp_servers.cadtwin]
command = "C:/path/to/cadtwin-mcp/.venv/Scripts/python.exe"
args = ["-u", "-m", "cadtwin.rigid.server"]
env = { CADTWIN_COACD_WORKERS = "2" }
startup_timeout_sec = 120
tool_timeout_sec = 3600
```

On Linux or macOS the interpreter is `/path/to/cadtwin-mcp/.venv/bin/python`. `codex mcp list` shows the
servers Codex knows about. The startup timeout leaves room for OpenCASCADE to load; the long tool timeout is a
safety margin, since inventories and builds run as background jobs and each tool call itself returns quickly.

## 2. An interactive session

Copy the STEP file into an empty folder (not inside `examples/<module>/`, where the recorded answers
and the design truth sit), start `codex` there and give the same first prompt as in the Claude Code guide.
Codex asks before each MCP tool call; approve the cadtwin tools when it does. Answer `round1/kinematics.json`
in the file or through the chat, then give the second prompt to apply the answers and build.

The tools only take absolute paths and refuse relative ones, so tell Codex the full path of the session
folder if it starts with relative ones.

## 3. Unattended runs with codex exec

For a scripted run nobody is there to approve the tool calls. Tell Codex that the server's tools are approved
in advance with `default_tools_approval_mode`:

```toml
[mcp_servers.cadtwin]
command = "C:/path/to/cadtwin-mcp/.venv/Scripts/python.exe"
args = ["-u", "-m", "cadtwin.rigid.server"]
startup_timeout_sec = 120
tool_timeout_sec = 3600
default_tools_approval_mode = "approve"
```

Then:

```
codex exec -C ./m01-session --json "<the first prompt>"
```

The same settings can be given on the command line with `-c`, which leaves your own `config.toml` alone:

```
codex exec -C ./m01-session --json \
  -c 'mcp_servers.cadtwin={command="C:/path/to/cadtwin-mcp/.venv/Scripts/python.exe", args=["-u","-m","cadtwin.rigid.server"], startup_timeout_sec=120, tool_timeout_sec=3600, default_tools_approval_mode="approve"}' \
  "<the first prompt>"
```

`--json` prints one event per line, including the thread id. To continue the same conversation with the second prompt, put
`-C` before `resume`: `codex exec -C ./m01-session resume <thread id> "<the second prompt>"`.

## 4. Sandboxing on Windows

If Codex runs with a sandbox that only allows writes inside the workspace, the server may not be able to keep
its job records in the default place (`%LOCALAPPDATA%/cadtwin/jobs`). Point it into the workspace:

```toml
env = { CADTWIN_STATE_DIR = "C:/path/to/m01-session/work/_jobs" }
```

The GPT-6.1 Sol interviews in `examples` were run with Codex CLI 0.164.0, reasoning effort `high`,
and a sandbox that could read the whole disk but write only to the session folder.
