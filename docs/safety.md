# Tool Governance & Safety

When an LLM can call tools, you need control over *which* tools run, *whether* a human signs off first, *what* leaks into traces, and *how much* a run is allowed to spend. The toolkit handles these with five cooperating mechanisms:

- **Risk metadata** on each tool (`@tool(risk_level=..., requires_approval=...)`).
- **Gates** that run before execution — block dangerous tools, require approval, or dry-run.
- **Structured results** (`ToolResult` / `ToolError`) so failures are data, not exceptions, and exception text is redacted.
- **Output and time limits** the executor imposes on every tool — `max_output_chars` and `timeout_s`.
- **Budgets** (`BudgetPolicy`) that cap a flow's calls, tokens, cost, and wall-time.

The execution pipeline for every tool call is: **resolve → validate & coerce arguments → gates (in order) → call-count budget → execute within `timeout_s` → structure the result, redacting error text and audit → cut it to `max_output_chars`**.

---

## Risk metadata

Tag a tool with its risk profile at definition time. This attaches a `ToolRuntimePolicy` the gates read later.

```python
from ai_arch_toolkit import tool

@tool(risk_level="high", requires_approval=True, approval_reason="Deletes data")
def delete_table(name: str) -> str:
    """Drop a database table."""
    return f"dropped {name}"
```

`ToolRuntimePolicy` fields: `capability` (str label), `risk_level` (`"low" | "medium" | "high" | "critical"`), `requires_approval` (bool), `approval_reason` (str), `max_output_chars` (int or `None`, default 200 000) and `timeout_s` (float or `None`, default 120) — see [Output and time limits](#output-and-time-limits). Risk metadata travels with the tool but stays out of the schema sent to the provider — only gates see it.

A tool built at run time from a JSON Schema takes the policy itself, `tool_from_schema(handler, ..., policy=ToolRuntimePolicy(risk_level="high", requires_approval=True))` (see [Tools from a JSON Schema](tools.md#tools-from-a-json-schema)); without one it is a low-risk tool that needs no approval. A tool that reaches another system on the model's behalf, an MCP server's for one, usually wants approval: its gates, approval, budget and metering are those of any other tool, and nothing in its schema can loosen them.

Every tool in `ai_arch_toolkit.toolkit.tools` declares its `capability`: `"network"` or `"compute"` in the safe namespace, and `"filesystem"`, `"shell"`, `"python"` or `"network"` in `dangerous`. A test reads each tool's code and checks that the label matches what it reaches, and that nothing touching files, a shell or an evaluator sits outside `dangerous`.

---

## Output and time limits

The governed executor bounds every tool it runs — the toolkit's and yours — so a missing limit in one tool cannot flood the model or stall a run:

- **`max_output_chars`** (default 200 000): the text the model receives (`to_model_text()`) keeps at most its first `max_output_chars` characters — up to the last line break in their second half, when there is one — followed by a line `[chars 0-N of M | cut at the output limit; ask for less]`, and `result.metadata["truncated"]` records `{"chars": M, "kept": N}`. A structured value that is too long becomes its cut JSON text; an error keeps its type and has its message cut.
- **`timeout_s`** (default 120): past it the call returns `ToolResult.failure("timeout", ...)` (`retryable=True`). An `async def` tool is cancelled. A synchronous tool runs in a daemon thread of its own — also on the sync path, `execute()` and `run_tools_sync()` — which the executor stops waiting for; a thread cannot be killed, so the tool may still finish in the background, but it never holds up `asyncio.run()` or the end of the process.

Set them per tool, or switch one off with `None`:

```python
@tool(timeout_s=600, max_output_chars=None)
def export_report(month: str) -> str:
    """Build the monthly report (slow, and the caller wants all of it)."""
    ...
```

A `ToolGroup` takes a ceiling for all its tools — `ToolGroup(*tools, max_output_chars=20_000, timeout_s=30)` — and the stricter of the group's and the tool's own applies: a group tightens its tools, never widens them.

> A timeout only helps while the tool releases Python's GIL (waiting on I/O, or running Python code). One long call into C — a catastrophic regular expression, arithmetic on enormous integers — holds the GIL, and nothing in the process can interrupt it, the executor's timeout included. Refuse such inputs before the call: the toolkit's `math_eval` estimates each result's size before computing it, and `regex_search` refuses texts over 20 000 characters and runs each match in a child process it kills after 5 seconds, so a pattern that backtracks is refused instead of freezing the program (D66).

---

## Structured results

`ToolGroup.execute()` / `async_execute()` and the standalone `execute_tool()` / `async_execute_tool()` never raise on a tool failure. They return a **`ToolResult`**:

```python
result = await group.async_execute(tool_call)

result.ok          # bool — did it succeed?
result.value       # the return value (when ok)
result.error       # a ToolError (when not ok)
result.metadata    # audit info, e.g. gate decisions under metadata["audit"]

result.to_model_text()   # LLM-safe string to send back as a tool_result
result.to_dict()         # JSON-serializable form
```

A **`ToolError`** is structured so an agent (or your retry logic) can reason about it:

| Field | Meaning |
|-------|---------|
| `type` | error code — from a fixed set for the executor's own failures (see below), so retry/branch logic can switch on it |
| `message` | human-readable message; the executor redacts the ones it writes from an exception or an argument error, not a gate's or the tool's own |
| `retryable` | whether retrying might succeed |
| `safe_to_show` | if `False`, `to_model_text()` hides the message from the model |
| `details` | structured extra context |

The executor draws the `type` of its own failures from a fixed set:

- **Governance blocks** — `"dangerous_tool_blocked"`, `"approval_denied"`, `"max_calls_exceeded"`, and `"permission_denied"` from the [`PathScopeGate`](#filesystem-scope). A budget denial is not among them: it is raised, not returned (see [Cumulative budgets](#cumulative-budgets)).
- **Resolution / execution** — `"unknown_tool"` (no matching function), `"validation_error"` (arguments that don't fit the tool's schema or signature — see [Argument validation](#argument-validation)), `"runtime_error"` (any exception raised by the tool itself, `TypeError` included; `retryable=True`), `"timeout"` (the tool did not finish within its `timeout_s`; `retryable=True`).
- **The tool's own** — a tool that cannot answer raises `ToolFailure(type, message, retryable=..., details=...)`, and the result carries its type: `"not_found"`, `"validation_error"` (the same type as a schema failure: for the agent, the same matter), `"upstream"`, `"rate_limited"` or `"permission_denied"` (a path a [`FilesystemPolicy`](#filesystem-scope) refuses: the gate's word too). The toolkit's tools all do; the HTTP door's failures are `rate_limited` for a 429, `not_found` for a named resource that does not exist, `validation_error` for a missing key or an invalid address, the type that the service's own error gives (a 400 that names a bad argument is a `validation_error`), and `upstream` otherwise, retryable for a 5xx, a timeout or a network error. The executor never repeats a call by itself.

`run_tools()` and the ReAct flow send a failed call's result back with `is_error`: the Anthropic adapter passes it as the `tool_result` block's `is_error`, the Gemini adapter puts the result under the `error` key of the function response, and the other providers read the `Tool error [type]: …` text.

Construct results directly when writing custom executors:

```python
from ai_arch_toolkit import ToolResult

ToolResult.success(value, metadata=None)
ToolResult.failure("network_error", "backend unreachable", retryable=True)
```

> Exceptions raised inside a tool, a `ToolFailure` included, are caught and wrapped into a failed `ToolResult` with the message **redacted** (not hidden): the agent sees `"connection failed"`, never `connection_string=postgres://user:pw@host`.

### Argument validation

Before any gate runs, the arguments are checked against the tool's input schema and coerced where the intent is unambiguous — local models in particular often send `"3"` for an integer. A string, number or boolean of the wrong type that says something else (`"abc"` for an integer, a number for a list) is refused, and so is a value the function's annotation cannot take (`"2026-13-01"` for a `date`). Gates and approval handlers therefore see the coerced JSON, not the function's own types (`"2026-12-29"`, not a `date`), and a call that fails validation never reaches a human, a `max_calls` budget, or the meter.

| Schema | Accepted | Coerced |
|--------|----------|---------|
| `integer` | ints | integral floats and integer strings (`"3"`, `"3.0"`); booleans are refused |
| `number` | ints, finite floats | numeric strings; booleans are refused |
| `boolean` | booleans | `"true"` / `"false"`, any case |
| `null` | `null` | nothing |
| `enum` | listed values | checked after coercion |
| `minimum` / `maximum` at a parameter's top level (a `Range`, or a `schema=` override) | numbers inside the bounds, both included | checked after coercion; the refusal names the range |
| `anyOf`, `oneOf`, a `type` list (`["integer", "null"]`) | a value that already matches a branch | otherwise the first branch that coerces it (`int \| str` keeps `"1"` a string); a `oneOf` is read as an `anyOf`, and each branch keeps its parent's other keywords (`{"type": "integer", "oneOf": [{"const": 1}, …]}` coerces `"2"` to `2`). Past 1,000 alternatives the value passes as it came, for the tool's own validation |
| `array`, `object` | a list, an object | JSON text (`"[1, 2]"`) is read as what it holds. The values inside are converted to the function's annotation (`["1"]` for `list[int]`), and one that does not fit is refused; in a [`tool_from_schema`](tools.md#tools-from-a-json-schema) tool they stay as they came |
| `string`, untyped | anything | nothing for `str` and `Any`; text for a `date`, `Decimal`, `UUID` or `Path` parameter is converted for the function, and refused when it does not fit |

Required arguments must be present, arguments the schema doesn't declare are refused unless the function takes `**kwargs` and the schema's root leaves them open — `additionalProperties: false` at the root refuses them even then — and the call must bind to the function's signature. A parameter typed `X | None` without a default is optional in the schema; when the model omits it, the function receives `None`. An explicit `null` is accepted only where the parameter admits it — a `None` default, an annotation that includes `None`, or no usable annotation (`Any`, untyped); elsewhere it is a `validation_error` like any other wrong type (`width: int` refuses `null`). An argument that arrives through `**kwargs` — every argument of a [`tool_from_schema`](tools.md#tools-from-a-json-schema) tool — has no annotation to read, so its schema decides: `null` passes where the schema is untyped or names `null` among its types or branches. A failure returns `validation_error` with a message the model can act on; when one argument is at fault, `result.error.details["argument"]` names it. A string too long for Python to convert to an integer is a validation error too, never an exception.

A call whose arguments could not be read (they were no JSON object, or the answer reached `max_tokens` inside them) arrives with their text under the one name `_raw`. No tool runs with it, whatever its schema takes, nobody is asked to approve it, and the model is told. A trace leaves the text out of the call and of the answer kept beside it, since nobody knows whether it holds a secret (an error that a provider's library raises may still quote it); `call.input["_raw"]` has it. Raise `max_tokens` when an answer was cut. The other calls of that answer run. The exception is a Claude stream whose inputs are invalid JSON in the middle: its library cannot read the answer, and the call raises `ResponseError`. A `_raw` that the model sends in valid JSON is an argument like any other.

---

## Gates

A gate runs *before* a tool executes and can **pass** (return `None`), **block**, **modify the arguments**, or **dry-run**. Gates implement the `ToolGate` protocol (`check` / `check_sync`). You wire them into a `ToolGroup` two ways:

- `gates=[...]` — explicit gates (e.g. `DangerousToolGate`, `DryRunGate`), run in order.
- `approval_handler=...` — the group manages an `ApprovalGate` for you and **always runs it last**.

> Don't pass your own `ApprovalGate` in `gates=`; use `approval_handler=`. The group appends its own approval gate, so a hand-placed one would be double-gated and denied.

Beyond gates, `ToolGroup(max_calls=N)` caps how many tools the group runs in its whole life, over every run and thread that shares it — the call past the cap is blocked with `max_calls_exceeded`, and the model goes on without it. The counter is not a gate: it is taken once the call has passed validation and the gates, in one step, so calls made at the same time, from several threads or event loops, never exceed it. Call `group.reset()` to start counting again, when no other run uses the group. For a cap per run, pass `BudgetPolicy(max_tool_calls=N)` to the run: past that one the run stops (see [Cumulative budgets](#cumulative-budgets)).

### Dangerous tools

The tools in `ai_arch_toolkit.toolkit.tools.dangerous` execute real side effects, so each one declares its risk and **requires approval**:

| Tool | `capability` | `risk_level` |
|------|--------------|--------------|
| `run_command` | `"shell"` | `"critical"` |
| `python_repl` | `"python"` | `"high"` |
| `csv_read`, `read_file`, `list_directory`, `search_files` | `"filesystem"` | `"high"` |
| `write_file`, `append_file`, `make_directory`, `move_path` (from [`filesystem_tools`](#filesystem-scope)) | `"filesystem"` | `"high"` |
| `http_get`, `scrape_text` | `"network"` | `"high"` |

Run through a `ToolGroup`, `execute_tool()` / `async_execute_tool()`, `run_tools()` or an agent without an `approval_handler`, every call to them with valid arguments returns `approval_denied` (invalid arguments return `validation_error` first); supply a handler to let them run (see [Human approval](#human-approval)). Calling the function directly (`read_file("notes.txt")`) bypasses governance entirely; a tool of `filesystem_tools` still checks its paths with its policy.

What a yes gives, since approval is the protection here:

- **`run_command`** runs with the environment of your program, its API keys included, and the model reads the output: `env` shows them to it. Start the program with only the keys it needs if you allow this tool.
- **`http_get` and `scrape_text`** read any `http(s)` address, on this computer and the private network too. A redirect to another host is refused.

To let only some hosts through, add a [gate of your own](#custom-gates):

```python
from urllib.parse import urlsplit

from ai_arch_toolkit import GateBlock, ToolGroup
from ai_arch_toolkit.toolkit.tools.dangerous import http_get

class HostGate:
    def __init__(self, *hosts: str) -> None:
        self.hosts = hosts

    def check_sync(self, ctx):
        host = urlsplit(ctx.tool_call.input["url"]).hostname   # an address it cannot read fails the call
        if host in self.hosts:
            return None
        return GateBlock(error_type="permission_denied", message=f"{host} is not an allowed host.")

    async def check(self, ctx):
        return self.check_sync(ctx)

group = ToolGroup(http_get, gates=[HostGate("docs.python.org")], approval_handler=approve_handler)
```

It compares names only: any port of an allowed host passes, an allowed name may lead to a private address, and the gate does not see an address the approver changes.

`DangerousToolGate` blocks tools by name before approval is even requested — use it to switch them off outright:

```python
from ai_arch_toolkit import ToolGroup, DangerousToolGate
from ai_arch_toolkit.toolkit.tools.dangerous import run_command

group = ToolGroup(run_command, gates=[DangerousToolGate(blocked=["run_command"])])

result = await group.async_execute(call)   # call -> run_command
result.ok            # False
result.error.type    # "dangerous_tool_blocked"
result.error.message # "The tool 'run_command' did not run: it is marked dangerous, and this
                     #  run does not allow dangerous tools."
```

The message is written for the person the model repeats it to.

`DangerousToolGate(*, blocked, allow=False)` — names in `blocked` are refused; set `allow=True` to turn the gate into a no-op (e.g. flip it per environment).

### Filesystem scope

The module-level `read_file`, `list_directory`, `search_files` and `csv_read` read any path the process can. To keep an agent's files inside chosen folders, give it the tools of `filesystem_tools(policy)` instead, bound to a `FilesystemPolicy`:

```python
from pathlib import Path

from ai_arch_toolkit import ToolGroup
from ai_arch_toolkit.toolkit.tools.dangerous import (
    FilesystemPolicy,
    PathScopeGate,
    filesystem_tools,
)

policy = FilesystemPolicy(
    read_roots=(Path("docs"), Path("notes")),
    write_roots=(Path("notes"),),
    cwd=Path("notes"),          # where the agent's relative paths start (default: the working directory)
    max_write_bytes=1_048_576,  # the most one write or append carries (the default)
)
group = ToolGroup(
    *filesystem_tools(policy),
    gates=[PathScopeGate(policy)],
    approval_handler=review,    # your handler, as in Human approval
)
```

Each root must be an existing folder, and is stored canonical; a relative root or `cwd` is taken from the process's working directory when the policy is built, and the agent's relative paths start from `cwd`. With `read_roots`, the factory gives `read_file`, `list_directory`, `search_files` and `csv_read`, with the names, schemas and approval of the module-level ones; with `write_roots`, `write_file`, `append_file`, `make_directory` and `move_path`. No tool deletes: `delete_roots` is there for an app's or an MCP server's own tools, mapped in the gate. Every one of them needs approval, call by call.

**One check, in two places.** `policy.check(path, action)` gives the path canonical, or raises `FilesystemPolicyError` (a `PermissionError`). A relative path starts from `cwd`, `~` is expanded, and only `os.path.realpath(strict=os.path.ALLOW_MISSING)` resolves links and `..`, so a path that does not exist yet resolves as far as it does. Then:

- to read, the target must be inside a read root;
- to write (or delete), the folder that holds the path must be inside a root of that action. The last part is not resolved: it is never a link, `.` or `..`. A root, or a folder that holds one, is never created, moved or replaced;
- case is never folded: on a case-insensitive disk, a path spelled in another case than its root is refused, never let through.

Nothing is learnt about what lies outside the roots. The check looks at nothing there before it tests the roots, and every path that resolves outside them, or fails to resolve out there (through a file, a loop of links, a folder the process cannot search), gets one refusal: `'<path>' is outside the folders this policy lets the agent read (<roots>); pick a path inside one of them.` It names the path as the agent gave it, never where it leads, so whether something is there, a file, a folder or a link, and where a link points, never shows. A path that cannot be one is a `ValueError`, and the tools say `validation_error`, as for any wrong argument: a null character anywhere, and, inside the roots, a part that is a file or links that loop (a name too long there is a `validation_error` too).

The `PathScopeGate` runs the check before anyone is asked. A refused call is a `permission_denied` block, never approved, run or metered, with what was refused under `result.metadata["audit"]["filesystem"]`. An allowed call goes on with its paths canonical, so the approver, and a `DryRunGate` placed after the gate, see which paths the call names. That is not a promise about the files there: the guarantee is that the call acts inside the roots, and a file or folder changed inside them after the approval is acted on as it is then.

The tool runs the same check again right before it acts. That closes what the gate cannot see: a path the approver changed (`modified_args`), a folder swapped for a link while a person decided, and a run without the gate (`execute_tool()` and `run_tools()` with a list of tools add only the approval gate). The tool's refusal is the same word, `ToolFailure("permission_denied", …)`, and it counts as a call that ran. The gate and the tool read the check's answer the same way, so one path gets one failure, in the same words, with or without the gate: an argument that is not a path at all (a number, a null character, a path through a file) is left by the gate to a tool of `filesystem_tools` bound to the same policy, which fails it with `validation_error` after the approval (a write tool's preview says so before); any other tool, which may not check it, gets a `permission_denied` block.

The gate knows each tool's path arguments from a map. By default it holds the eight tools: `path`, `directory` for `search_files`, and `source` and `destination` for `move_path`. `PathScopeGate(policy, paths={"my_tool": {"target": "write"}})` adds a tool, or replaces one tool's map. An omitted argument takes its schema default (`list_directory()` lists the policy's `cwd`); one without a default is refused. The gate also refuses a `list_directory` pattern with a `..` part, as the bound tool does, and a `move_path` the move rule below refuses. A tool of `capability="filesystem"` that the map does not name is blocked, and the block names its arguments to map. `tool_from_schema` sets no capability, so an MCP server's file tool is blocked only when the app declares it, `policy=ToolRuntimePolicy(capability="filesystem", ...)`; otherwise the gate does not know it touches files, and lets it pass untouched.

**How the tools touch files.** After the check, a tool opens what it touches from its root down, one folder at a time with `O_DIRECTORY | O_NOFOLLOW`, and acts inside the folder it opened. A link put in the place of a folder, or of the file, after the check fails a write or a file read with `permission_denied` instead of leading outside. A listing or a search through a folder swapped that way answers without what is outside: an empty listing, or a search that names the files it could not read, not a failure.

- The four writes take turns: one at a time in a process, whatever their policy, so no two of them interleave (a turn of ReAct runs its calls in parallel). A write that waits more than 30 seconds for another fails with `upstream`, retryable, instead of running after its call gave up.
- `write_file` writes a temporary file in the target's folder (`O_CREAT | O_EXCL | O_NOFOLLOW`, mode `0o666` under the umask) and syncs it. The file then takes the target's name in one step, and the folder is synced. Without `overwrite` that step is `os.link`, which refuses a name that exists, so a file another process puts there first stays, and the write fails; with it, `os.replace`, and the file keeps the old one's permission bits. A reader never sees half a file. The text is written in UTF-8 with its line ends as given; `content` that is not text is a `validation_error`.
- A folder that cannot be synced once the name is in place (some filesystems refuse, `EINVAL`) does not fail the call: the change is made, and the answer ends with a note that it may not survive a crash. The same holds for `make_directory` and `move_path`.
- `append_file` adds to a regular file that has no other hard link. It is not atomic.
- `move_path` only renames, so it never copies: a move to another volume is refused. Without `overwrite`, a file moves by `os.link` and then `unlink` of its old name, and the old name is removed only while it still names the moved file: if another process gives it to another file in between, that file stays, and the answer says so. Two hard links of one file are refused (POSIX `rename` would leave both and report success); a rename that only changes the case of a name, on a case-insensitive disk, goes on. A file the agent cannot read never moves where it reads (see below).
- No open waits on a pipe or a device: every open is non-blocking.

Limits to know:

- **POSIX only for writes.** On Windows, `filesystem_tools` with `write_roots` raises `NotImplementedError` when it is built. The bound reads work there, but they open the path as it is, so the time between the check and the open stays open.
- **Not a sandbox.** `run_command` reaches any file the process can: keep it out of a group a policy is meant to bound. A module-level read tool has no check of its own: in a group with the gate it gets canonical paths, but a path an approver changes reaches it as it is. Use the factory's tools.
- **Write roots are not read, and no move makes them read.** A folder may be a write root and not a read root (`write_roots=(home,)`, `read_roots=(home / "project",)`): the agent writes there and reads nothing. Of the four writes, only `move_path` brings bytes the agent did not send, so it is the one that could open such a folder to reads, by moving `~/.secret` into the project. The rule is exactly that: a move whose destination the policy reads and whose source it does not is refused, `permission_denied`, by the gate and by the tool. A move out of a read root, or between folders the agent does not read, goes on. Case errs on the side of refusing: the destination counts as read whatever the case of its letters, the source only as spelled. What stays: `write_file` without `overwrite` and `make_directory` say whether a name exists in a write root, never what a file holds.
- **Hard links.** A path cannot tell a hard link from a file, so a hard link inside a root to a file outside it reads like any file there. `append_file` refuses a file with other links, and `write_file` with `overwrite` replaces the name, so the other link keeps the old file.
- **A new file.** `overwrite` writes a new file: other hard links keep the old one, and its ACLs, extended attributes and owner are not carried over.
- **Leftovers.** A process killed during a write can leave a `.ai-arch-*.tmp` file in the target's folder, and one killed during a move by link can leave the file under both names.
- **Another process.** The writes of one process take turns; a write from another process, or from an app's own tool, still can land between the two steps of a move by link, after its last look at the old name, and that file would then be removed. The window is the time between one system call and the next.
- **A preview is a picture, not a lock.** Each write tool tells the approver, and a dry run, what the call will do: `replace /…/a.md (1204 → 1311 bytes)` and a unified diff of the lines that change (cut at 80 lines or 8 KB; none when the file is binary, or it or the new text is over 256 KB), `create …`, `append 6 bytes to … (14 → 20 bytes)`, `make folder …`, `move file … to …`, or `will fail (<type>): <why>`. It checks the paths with the policy and reads from the root down without following a link, and never writes; but the files may change before the call runs, and the tool checks again then. `request.arguments` still holds the whole `content`.

### Web search tools

`brave_search` and `tavily_search` are not dangerous tools: like the other network tools, each declares `capability="network"`, `risk_level="low"` and no approval, so a group or an agent runs them without an `approval_handler`. Each search is billed on your key, and the cost is the budget's to bound: the meter charges what the service billed, and under a strict budget or a shared `max_cost` it holds one unit before the call ([Cumulative budgets](#cumulative-budgets), [Pricing](pricing.md#paid-tools)). Two things to weigh before handing them to a model:

- **The query leaves your process.** It carries whatever the context puts in it, a user's words or a document's, and goes to Brave or Tavily. A page or a tool result that tells the model what to search for can steer it there.
- **The results are third-party text.** Titles and snippets come from pages nobody vetted, and the model reads them as it reads any tool result; the toolkit adds no label. It only leaves out any result whose URL is not `http(s)`, so a `javascript:` or `data:` link never reaches the model.

An app that wants a person to see each query re-decorates the tool, which keeps its name, schema and price, or adds a [gate of its own](#custom-gates) that reads `ctx.tool_call.input["query"]`:

```python
from ai_arch_toolkit import ApprovalDecision, ToolGroup, tool
from ai_arch_toolkit.toolkit.tools import brave_search

reviewed_search = tool(
    capability="network",
    risk_level="medium",
    requires_approval=True,
    approval_reason="Sends the query to Brave Search, billed per search.",
)(brave_search)


def review(request):  # request.arguments holds the query as the model wrote it
    answer = input(f"Search Brave for {request.arguments['query']!r}? [y/N] ")
    return ApprovalDecision.approve() if answer == "y" else ApprovalDecision.deny(reason="declined")


group = ToolGroup(reviewed_search, approval_handler=review)  # no handler: every call denied
```

The handler is the one [Human approval](#human-approval) describes: it may also be async, on the async path. This one holds the program while the person reads, as `input()` does.

### Human approval

For tools marked `requires_approval=True`, supply an `approval_handler`. The handler receives an **`ApprovalRequest`** (with the *real, unredacted* arguments so it can decide) and returns an **`ApprovalDecision`**. With no handler, approval-required tools are **denied by default**.

```python
from ai_arch_toolkit import ToolGroup, ApprovalDecision

def approve_handler(request):
    # request.tool_name, request.arguments, request.risk_level, request.reason, request.preview
    if request.tool_name == "delete_table" and request.arguments["name"].endswith("_tmp"):
        return ApprovalDecision.approve(reviewer="ci-bot")
    return ApprovalDecision.deny(reason="manual review required")

group = ToolGroup(delete_table, approval_handler=approve_handler)
result = await group.async_execute(call)   # approved -> result.ok is True
```

`request.preview` is text for the person deciding. By default it is the tool's name and arguments as JSON, `delete_table({"name": "logs_tmp"})`. A tool with a preview hook, `@tool(preview=fn)` or `tool_from_schema(..., preview=fn)`, writes its own: `fn` receives a copy of the call's arguments as they reach the approval (validated, and changed by any gate before it, such as the canonical paths of a `PathScopeGate`) and returns text. Either preview is cut at 16,000 characters with a note saying so (`[preview cut at 16000 of 200031 characters]`); `request.arguments` stays whole. The hook runs in a daemon thread of its own, on both paths, in a copy of the caller's context, so one that reads files never holds the loop. A hook that raises, returns anything but text, or has not returned within 10 seconds is logged, and the preview falls back to the JSON one; a hook that never returns is left to finish on its own, and holds neither the approval nor the end of the process. A hook should only read: the filesystem write tools' previews show the change, a diff included (see [Filesystem scope](#filesystem-scope)).

`ApprovalDecision` factories:

```python
ApprovalDecision.approve(*, modified_args=None, reviewer=None, reason="", metadata=None)
ApprovalDecision.deny(*, reviewer=None, reason="", metadata=None)
```

Returning `modified_args` from `approve(...)` runs the tool with **substituted arguments** — useful for narrowing a request (e.g. forcing a safe target) before letting it through. `modified_args={}` runs it with no arguments; only `None` keeps the model's. The full request/decision is recorded under `result.metadata["audit"]["approval"]`, also when the approved call then raises or times out.

Only the status `"approved"` runs the tool. An `ApprovalDecision` built with any other one, such as `"rejected"` or `"pending"` read from a form or a queue, is a denial, and so is an answer that is not an `ApprovalDecision`, a plain `True` included. Both are logged as a warning.

A handler that raises does not run the tool either, and neither does a gate that raises or answers with anything but a gate result. The crash is logged with the place where it happened and with its [secrets](#trace-redaction) hidden, and the call fails with `runtime_error`, or with the type of the `ToolFailure` that was raised, so the other calls of the turn keep their results. A budget denial and a cancellation still propagate.

The handler may be sync or async — with one caveat: on the **synchronous** execution path (`group.execute()`, `execute_tool()`) an async handler cannot be awaited, so it is **auto-denied** with reason `"Synchronous execution cannot await approval handler"`, and logged as a warning. Use the async path (`async_execute()` / `async_execute_tool()`) whenever your handler is a coroutine.

The handler runs where the call runs, so a plain one holds the event loop until it returns: while it waits in `input()`, every other agent, timer and time limit of the program waits too. That is fine in a script with one agent; elsewhere, make it async. `timeout_s` counts from the start of the tool, so it does not limit the wait for an answer. The time limit of a step or of a run does, but it stops the step or the run, and the call is not simply denied. Write a limit in the handler:

```python
import asyncio

async def ask(request):
    try:
        async with asyncio.timeout(300):
            answer = await ask_in_chat(request.preview)   # yours: a chat, a web form, a queue
    except TimeoutError:
        return ApprovalDecision.deny(reason="nobody answered in time")
    return ApprovalDecision.approve() if answer == "yes" else ApprovalDecision.deny()
```

A question on the terminal cannot be taken back. `await asyncio.to_thread(input, "Run it? ")` leaves the loop free, but the thread goes on waiting after such a limit, and the program does not end until someone presses Enter.

### Dry run

`DryRunGate(dry_run=True)` short-circuits execution and reports what *would* have run, without side effects — useful for previews and tests.

```python
from ai_arch_toolkit import DryRunGate
group = ToolGroup(run_command, gates=[DryRunGate(dry_run=True)])
```

A dry-run result is `ok=True` with `value="[dry-run] would call <tool>"`, carries `metadata["governance"] == {"outcome": "dry_run", "executed": False}`, and records the arguments that *would* have run under `metadata["audit"]["arguments"]`. For a tool with a preview hook it also records what the call would do, the text an approver would see, under `metadata["audit"]["preview"]` (redacted like the rest of the audit). Nothing runs, nothing is metered, and no approver is asked. Only a dry run carries that outcome: a blocked call says why in `result.error.type`, and a call that ran, whether it worked or not, has no `metadata["governance"]`. Placed after a `PathScopeGate`, a dry run of `write_file` shows the diff of the change with the paths canonical and nothing written.

### Custom gates

A gate is any object with `check_sync(ctx)` and `async check(ctx)` — the runtime-checkable `ToolGate` protocol. Both receive an `ExecutionContext` — `ctx.tool_call` (the `ToolCall`: `name`, `input`) and `ctx.definition` (the `ToolDefinition`: `fn`, `schema`, `policy`, `preview`) — and return `None` to pass, or a `GateResult`:

- `GateBlock(error_type=..., message=..., safe_to_show=True, retryable=False, audit={})` — refuse the call with a structured failure.
- `GateModify(args=..., audit={})` — let the call run with these arguments.
- `GateDryRun(audit={})` — report the call without running it.

```python
from ai_arch_toolkit import ExecutionContext, GateBlock, GateResult, ToolGate, ToolGroup

class ReadOnlyGate:
    """Refuse every tool tagged @tool(capability="write")."""

    def check_sync(self, ctx: ExecutionContext) -> GateResult | None:
        if ctx.definition.policy.capability == "write":
            return GateBlock(error_type="dangerous_tool_blocked", message="Read-only mode.")
        return None

    async def check(self, ctx: ExecutionContext) -> GateResult | None:
        return self.check_sync(ctx)

assert isinstance(ReadOnlyGate(), ToolGate)
group = ToolGroup(save_note, read_notes, gates=[ReadOnlyGate()])
```

One group's gates serve concurrent calls, so keep them stateless. Gate modifications chain: each gate — the approval gate last — sees the arguments as the gates before it left them, and every `GateModify` (including an approval handler's `modified_args`) is validated against the tool's schema again before the next gate runs.

The person is asked last, so your gates do not see what the approver changed: a gate that lets only `/tmp` through sees the model's `/tmp/a`, and the tool then runs on the path the approver put in `modified_args`. Where that matters, check in the tool itself, as the tools of `filesystem_tools` do, or in the handler before it answers `approve(modified_args=...)`.

### Executing a single tool call

When you're not using a `ToolGroup`, run one call against a plain list of functions:

```python
from ai_arch_toolkit import execute_tool, async_execute_tool

result = execute_tool(tool_call, [get_weather, delete_table], approval_handler=approve_handler)
result = await async_execute_tool(tool_call, [get_weather], approval_handler=None)
```

---

## Trace redaction

Traces and tool results can carry secrets. The redactor walks a payload recursively — through dicts, lists, tuples, and dataclasses — masking them by **key name** and by **value pattern**:

- **Sensitive key fragments** (in any case, `-`, `_` and camelCase alike — any key *containing* one is masked wholesale): `access_key`, `api_key`/`apikey`, `authorization`, `bearer`, `connection_string`, `database_url`, `passphrase`, `passwd`, `password`, `private_key`, `secret`. A key that *ends* in `cookie` or `credential`, singular or plural, or that has the word `pwd`, is masked too, and so is one with `token` in it, except a count (`input_tokens`, `max_tokens: 500`) and a `tokenizer`. `cookie_value` and `credential_type` are left as they are.
- **Value patterns**: PEM private-key blocks (one cut short included), an `Authorization:` header, whose scheme (`Basic`, `Digest`, `Splunk`) stays (after a scheme that is not a common one, a credential that is short and has no digit stays too), a `Cookie:` or `Set-Cookie:` line, both also in a request that JSON holds as text, `Bearer <token>`, the keys and tokens of OpenAI and Anthropic (`sk-…`), xAI, Groq, Google, GitHub, GitLab, Hugging Face, npm, Stripe, AWS and Slack by their prefixes, JWTs, database and queue URLs (`postgres://…`, `mongodb+srv://…`, `rediss://…`), the `user:password@` of any other URL, env-style assignments that start a line, `export` included (`OPENAI_API_KEY=…`), and `key: value` / `key=value` pairs whose key ends in api-key, access-key, private-key, token, secret, password, passwd, passphrase, pwd or credential (`access_token: …`, `X-Api-Key: …`, `"password": "two words"`). In JSON written as text, at any depth, a quoted name also goes by the rule of the keys above (`"cookie": "…"`). A number, an object or a list under such a name is not hidden in text.

```python
from ai_arch_toolkit import redact, redact_text, RedactionPolicy

redact({"api_key": "sk-abc123", "city": "Lisbon"})
# -> {"api_key": "[REDACTED]", "city": "Lisbon"}

redact_text("Authorization: Bearer sk-secret-token here")
# -> "Authorization: Bearer [REDACTED] here"
```

Control behavior with a `RedactionPolicy`:

```python
RedactionPolicy(
    trace_mode="redacted",        # "metadata_only" | "redacted" | "full_debug"
    replacement="[REDACTED]",     # substitution string
)

redact(payload, RedactionPolicy(trace_mode="full_debug"))   # pass-through, no redaction
redact(payload, RedactionPolicy(replacement="***"))         # custom marker
```

| `trace_mode` | Effect |
|--------------|--------|
| `metadata_only` | a serialized trace (`trace.to_dict(trace_mode="metadata_only")`) keeps only metadata and drops payloads; `redact()` itself masks as in `redacted` |
| `redacted` | **default** — keep payloads but mask secrets |
| `full_debug` | no redaction (local debugging only) |

Redaction works on what the trace recorded. What a flow records in the first place is set by `Flow(trace_capture=...)`: by default (`"keys"`) a step's trace keeps the key names it could read and returned but not the state values or artifacts — its result's own `value` and `error` are kept, and the run's initial state is recorded with its values. `"none"` keeps only metadata, with no initial state; `"full"` keeps deep copies of the values. The redactor masks whatever was recorded. See [What a trace captures](flow-architecture.md#what-a-trace-captures).

`trace_mode` accepts the string literals above or the equivalent `RedactionMode` enum (`RedactionMode.REDACTED`, `.METADATA_ONLY`, `.FULL_DEBUG`). `Redactor(policy)` is the reusable object behind `redact()`; `redact()` / `redact_text()` are the one-shot helpers (a `None` policy uses the safe default).

Type handling to know about: `bytes` values are replaced wholesale; dataclasses are converted (`asdict`) then redacted; dicts, lists and tuples are walked element by element, and any other object (a set included) is redacted as its `repr()` text. Patterns only find secrets of a known shape: a password alone in a sentence stays. Another caveat — plain non-string scalars (`int`, `float`, `bool`, `None`) pass through **unredacted**, so a numeric secret is only caught when it sits under a sensitive *key* (e.g. `{"token": 12345}` is masked; a bare `12345` is not).

---

## Cumulative budgets

A `BudgetPolicy` caps an entire flow run. Attach it to a `Flow` via `budget_policy=`; the run's meter accumulates across every step (and every nested agent flow — they share one cumulative budget).

```python
from ai_arch_toolkit import Flow, BudgetPolicy

flow = Flow(
    step_a, step_b, step_c,
    budget_policy=BudgetPolicy(
        max_llm_calls=20,
        max_total_tokens=100_000,
        max_cost=0.50,     # USD, priced via the registry
        max_wall_s=60.0,   # seconds
    ),
)
result = flow.run_sync(state)
```

`BudgetPolicy` caps (all optional, `None` = unlimited): `max_llm_calls`, `max_tool_calls`, `max_input_tokens`, `max_output_tokens`, `max_total_tokens`, `max_cost` (USD), `max_wall_s`. Two knobs shape the token and cost caps:

- `reserve` (`"none"` default | `"strict"`) — `"strict"` reserves an estimated worst-case token/cost hold *before* each call, including a tool that a custom pricer (`budget_scope(..., pricer=...)`) prices; unknown or raising prices deny admission. `"none"` charges after the outcome, so the call that crosses a soft cap, and any in flight beside it, overshoots it.
- `unpriced` (`"fail_closed"` default | `"allow"`) — under a `max_cost` cap, `"fail_closed"` denies further work after an **unbounded** unknown cost (a provider-hosted server tool, a failed call sent with no output token limit, or a custom pricer that fails when an LLM call settles; a tool whose custom price fails is charged from the price table, where a tool that bills nothing is free and one that bills under a name with no entry is an unbounded unknown cost). A model without a price does not run under a meter at all: the call raises `UnpricedModelError` before anything is sent ([Pricing](pricing.md#unpriced-models-under-a-meter)). Bounded uncertainty consumes the cap and allows work within the remaining amount. `"allow"` permits unbounded unknowns (the cap may undercount). A soft budget admits a server-tool call; its unpriced settlement then blocks subsequent work.

Enforcement happens **at the charge site**: the meter denies the operation that would breach a cap, the call never happens, and nothing is charged. The denial (`BudgetExceeded`, a neutral `AdmissionDenied`; the plain `AdmissionDenied` when the meter's re-check under its lock catches a race) is terminal; the owning (outermost) flow converts it to `policy_decision="budget_exceeded"` in the trace, so `flow.run()` returns a normal `FlowResult` rather than raising. A flow run inside `budget_scope(...)` does not own the meter: there the denial propagates out of `flow.run()`.

The denial is an exception, so a step that catches `Exception` around its calls catches it too. The
refused call is not made, but the step ends well, and `result.error` and `result.denied_by` are
empty. Nothing then says that a call was refused: `result.meter.over_budget` says that a cap was
reached, which a run can do with no refusal, and a strict budget refuses before that. Let the denial
through, unless a partial answer is what you want:

```python
try:
    response = await llm.complete(prompt)
except AdmissionDenied:  # from ai_arch_toolkit.core
    raise
except Exception:
    response = None
```

How *tight* the cap is depends on the dimension:

- **Call caps are hard** — `max_llm_calls` / `max_tool_calls` are checked against committed + outstanding *counts* under the meter's lock, so they are exact even under concurrent (parallel-DAG) execution: a run can never overshoot them.
- **Token and cost caps under `reserve="none"` (the default) are soft** — a call is admitted while its token usage / cost is still unknown, and the cap denies only the calls that come after the settled total has passed it, so the total can overshoot `max_input_tokens` / `max_output_tokens` / `max_total_tokens` / `max_cost` by the combined in-flight calls. Use `reserve="strict"` to reserve a worst-case token/cost hold up front and make them hard as far as that hold is right: the input is held as the most tokens its content can take ([how](cost-control.md#strict-reservations)), the output at the limit sent, and a call that uses more than its hold (a long document given by its URL) still settles in full. It fails closed on unknown prices. An unbounded (unknown) cost fails closed regardless — see `unpriced` above.
- **Wall-time is checked between steps and whenever an LLM or tool call is admitted**, so work already running is not interrupted mid-flight (use `Policy(timeout=...)` for that).

The **meter is the single source of truth** for what a run consumed — read it off the result, never by summing anything yourself:

```python
report = result.meter            # BudgetReport | None (None only if unmetered)
report.cost                      # known USD spend
report.cost_at_most              # known + bounded uncertain USD; None if anything is unbounded
report.cost_uncertain            # True with bounded or unbounded uncertainty
report.unmeasured_delivery_count # replies delivered whose cost was not measured (alarm on these)
report.over_budget, report.breached   # which caps were reached, or stopped the run
result.total_cost, result.usage  # convenience: meter cost / token usage
```

The same `budget_policy=` works per run — `flow.run_sync(state, budget_policy=...)` overrides the construction-time one (both are ignored when the flow runs nested under an enclosing scope). `Agent.run(task, budget_policy=...)` behaves the same. Outside a Flow, wrap any LLM/tool calls in `budget_scope(BudgetPolicy(...))` (a context manager) and read `scope.snapshot()`.

### Failed LLM calls

Delivery disposition determines cost independently of retry eligibility. This table is the
failure-matrix contract for `complete`, `stream`, and `stream_events` and their sync wrappers.
Each adapter sets the disposition by its provider's documented billing: Anthropic does not
charge error responses, Gemini does not charge a 400 or a 500, and a 429 is unbilled, inside a
stream too, except one that an OpenAI-compatible server reports inside a 200 answer and one that
comes after the first part of a long Gemini answer; where billing
is not documented, or documented as possible (OpenAI, xAI, Meta, and any other error inside a
stream), the error is `indeterminate`. An adapter also knows whether its SDK handed the
request to the transport, so a failure before that point is `not_sent`.

| Failure | Disposition | Failed-attempt cost | Automatic recovery |
|---|---|---|---|
| Request refused before sending (`RequestError`: common validation, a model rule of the adapter, the SDK's own checks, `UnpricedModelError`) | `not_sent` | Known zero; no operation opens, except when the SDK refuses the request while sending it (after `prepare()`), which counts as a started call | Fix the request; no provider retry/fallback |
| HTTP 429 (`RateLimitError`) | `unbilled`; `indeterminate` inside a 200 answer of an OpenAI-compatible server, or after the first part of a long Gemini answer | Known zero when unbilled; else unknown, bounded with a budget estimator | Retry or fallback before delivery |
| HTTP 5xx (`APIError`, including 529) | `unbilled` (Anthropic; Gemini's 500), else `indeterminate` | Known zero when unbilled; else unknown, bounded with a budget estimator | Retry for configured statuses; fallback before delivery |
| Other HTTP errors (`APIError`, including 4xx) | `unbilled` (Anthropic; Gemini's 400), else `indeterminate` | Known zero when unbilled; else unknown, bounded with a budget estimator | Fallback before delivery; retry only for configured statuses |
| Connection failure (`TransportError`) | `not_sent` while connecting (never on xAI, whose gRPC errors do not say), else `indeterminate` | Known zero when not sent; else unknown, bounded with a budget estimator | Retry or fallback before delivery |
| Timeout (`ProviderTimeout`) | `not_sent` while connecting (never on xAI), else `indeterminate` | Known zero when not sent; else unknown, bounded with a budget estimator | Retry or fallback before delivery |
| Unreadable successful response, or a failure reported without a status (`ResponseError`) | `indeterminate` | Unknown, bounded with a budget estimator | Fallback before delivery |
| Caller cancellation after dispatch | `indeterminate` | Unknown, bounded with a budget estimator | Propagates; a later call or step recovery can run |
| Error after a stream item | Error's disposition | Unknown for an indeterminate error, bounded with an estimator | Propagates; no replay after delivery |
| Abandoned stream | `indeterminate` after dispatch | Unknown, bounded with a budget estimator | No automatic replay; a later call can run |

A stream only reserves admission when created. Rejection by middleware, closing it without
iteration, or cancellation while waiting for an inference slot releases the reservation without
counting a call. Every **started** attempt counts, including an unbilled 429 or a `not_sent` error
reported after start. `UsageEvent.delivery` records failed-work classification.

A failed response that reports its usage (Meta's `response.failed`) carries it on the error
(`ProviderError.usage`), and the failure is settled at that usage's price instead of an unknown
cost.

`Cost.unknown(reason, at_most=Money(...))` carries a bound separately from actual spend.
`MeterSnapshot.cost` sums known costs; `uncertain_cost` and `uncertain_cost_count` sum/count bounded
unknowns; `unknown_cost_count` counts only unbounded unknowns. Cost checks include known spend,
bounded uncertainty and outstanding holds. A successful retry adds its actual cost without
pretending that the failed attempt's bound was a charge.

A reply delivered without its usage (an OpenAI-compatible server that sends no usage chunk, an
Images API answer with `usage: null`, a Gemini answer whose `usage_metadata` sets no counter) and
without a cost the provider reported is bounded the same way as an indeterminate failure, below
(D67): `Cost.unknown("the provider reported no usage", at_most=...)`, never a known zero. Its
bound counts in `uncertain_cost`, so the cost checks see it and `unpriced="fail_closed"` does not
refuse the next call. It is also counted apart, in `MeterSnapshot.unmeasured_delivery_count`
(and `BudgetReport.unmeasured_delivery_count`): an app that bills its users from the meter raises
an alarm on it, since the bound is not what the provider charged. In the audit stream it is a
`UsageEvent` with `status == "settled"` and a cost that is not known. A model billed per image
(Meta's `muse-image-`, xAI's `grok-imagine-image`) reports its usage by the images it drew, with
or without tokens.

Under `reserve="strict"`, an indeterminate failure retains its own reservation as its bound.
Otherwise, with a soft budget or none at all, the meter bounds it by the worst case of the
request's facts at the run's prices (input as a [strict budget holds
it](cost-control.md#strict-reservations), output at the limit the request was sent with plus an allowance per image asked for), computing the request size
only then (D49). A step with `Policy(max_cost=...)` therefore passes after a failed attempt that
its retry recovered, as long as the bound fits the cap. Two failures stay
unbounded: a provider-hosted tool's, whose charge is not in the token counts, and that of a call
sent with no output token limit (the multi-agent Grok takes none), unless the output is free.

Middleware after hooks observe settlement first. Sync stream abandonment uses the captured
lifecycle handle, so cleanup can run safely from the consumer's thread.

---

### A budget several runs share

A `BudgetPolicy` caps one run. Runs in parallel spend from one ceiling when each is bound to the
same `SharedBudget`, seeded with what was already spent, from an app's ledger say (D57):

```python
from ai_arch_toolkit.core import RunConfig
from ai_arch_toolkit.toolkit.budget import BudgetController, BudgetPolicy, SharedBudget

today = SharedBudget(BudgetPolicy(max_cost=5.0), spent=ledger.spent_today())

config = RunConfig(controller=BudgetController(BudgetPolicy(max_cost=1.0)), shared=today)
await asyncio.gather(agent.run(task_a, config=config), agent.run(task_b, config=config))

today.snapshot().cost        # the seed plus what both runs spent
today.report()               # a BudgetReport against the shared caps
```

Every operation of a bound run is admitted against the shared ceiling too, under its own lock,
and its hold and settlement land in both meters. So that runs never pass `max_cost` together, an
operation holds its worst case there (the bound of [failed calls](#failed-llm-calls)), even in a
run with no budget of its own: near the ceiling, a call whose worst case does not fit is refused,
though its real cost might have. An operation that cannot be priced, or a call with no output token
limit, is refused under a shared cost cap, and with `unpriced="fail_closed"` a cost no one could bound closes it. Only `max_cost`,
`max_llm_calls` and `max_tool_calls` are shared; time and tokens stay per run. The core mechanism
is `SharedMeter(limits, spent=...)`, which `SharedBudget` builds from a policy.

## Step-level policy callbacks

Separate from run-wide budgets, a `Policy` on a `Step` or `Flow` decides what happens at each step's boundaries. The declarative callbacks:

| Field | Options | When |
|-------|---------|------|
| `on_timeout` | `"halt"` \| `"fallback"` | step exceeds `timeout` |
| `on_low_confidence` | `"retry"` \| `"escalate"` \| `"fallback"` | step result below `confidence_threshold` |
| `on_exhausted` | `"halt"` \| `"continue"` \| `"fallback"` | the last attempt failed, retries used up |

`"retry"` on low confidence runs the attempts the policy's `retry=RetryConfig(...)` allows — none by default (`max_retries=0`) — and once they are used up the step keeps its last result.

```python
from ai_arch_toolkit import Policy, RetryConfig, Step

policy = Policy(
    retry=RetryConfig(max_retries=2),
    timeout=10.0,
    on_timeout="fallback",
    confidence_threshold=0.7,
    on_low_confidence="retry",
    fallback=fallback_step,
)
step = Step(name="risky", fn=do_work, policy=policy)
```

See [Flow Architecture](flow-architecture.md#policy) for the full `Policy` model and how decisions feed the trace.

---

See also: [Tools](tools.md) for defining tools and the pre-built catalog · [Flow Architecture](flow-architecture.md) for budgets and policy inside agent flows.
