"""Batches, prompts and transcript checks for the rating agents of the visibility check.

The rating agents are Claude Code subagents. Claude Code writes each agent's transcript as JSON
Lines, one record per line, beside a meta file. check_attempt reads the fields that rater step 4
of docs/visibility_protocol.md needs: the prompt, what reached the agent around it, the model and
effort of every reply and request, the tool calls with their results, and the structured reply.
Anything a check does not recognise makes the attempt invalid.
"""

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from skanska_smavatten.visibility import SETTINGS, VISIBILITY

PROMPT_MARK = "The crops are the PNG files in this folder: "
PROMPT_TAIL = (
    PROMPT_MARK + "{folder}. Open each one and return one rating per crop, with the file name without .png as its id."
)
HARNESS_MARK = "The computed task text follows:\n"
# The workflow may relay the message of the author that started the run, in a user message before the prompt.
RELAY_START = "[Workflow harness \u2014 user request]"
RELAY_MARK = "this request wins:\n"
LISTING = ("ls", "dir", "get-childitem", "gci")
PATTERN_FLAGS = ("-filter", "-include")
FORBIDDEN = set("\n\r$(){}%;|&<>`~[],")
CONTENT_TYPES = {"text", "thinking", "redacted_thinking", "tool_use"}
ROW_TYPES = {"user", "assistant", "attachment", "api-request", "api-request-blob", "api-request-shape", "data-flow-records"}
# The context Claude Code adds to every agent, as in the rating setup's trial run; anything else is refused.
ATTACHMENT_TYPES = {
    "auto_mode",
    "credential_org",
    "date",
    "deferred_tools_delta",
    "deferred_tools_record",
    "environment",
    "mcp_instructions_delta",
    "model",
    "prompt_snapshot",
    "remote_session_change",
    "session_context",
    "skill_listing",
    "structured_output",
}
# Before the prompt, the workflow may also pass on the author's other messages of the session.
BEFORE_PROMPT_TYPES = ATTACHMENT_TYPES | {"queued_command"}
FILE_NAME = re.compile(r"[A-Za-z0-9_.-]+\.png", re.IGNORECASE)
PATTERN = re.compile(r"[A-Za-z0-9_*?.-]+")
FLAG = re.compile(r"-[A-Za-z0-9-]+")
FOLDER_IN_PROMPT = re.compile(r"in this folder: (.+?)\. Open each one")
ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


@dataclass(frozen=True)
class Attempt:
    """One planned attempt at rating one batch, in its own folder."""

    batch: str
    attempt: int
    folder: str
    ids: tuple[str, ...]


def batches(ids: list[str], size: int) -> dict[str, list[str]]:
    """The crop ids in rating batches of size, in id order: {"01": [...], "02": [...], ...}."""
    ordered = sorted(ids)
    return {f"{k // size + 1:02d}": ordered[k : k + size] for k in range(0, len(ordered), size)}


def expected_prompt(instruction: str, folder: str) -> str:
    """The task text a rating agent gets: the instruction and the sentence naming its folder."""
    return instruction.strip() + "\n\n" + PROMPT_TAIL.format(folder=folder)


def norm(path: str) -> str:
    """A Windows path in one spelling: a drive for a Git Bash path, single backslashes, no trailing slash, case folded."""
    path = re.sub(r"^/([A-Za-z])/", r"\1:/", path.strip())
    return re.sub(r"\\+", r"\\", path.replace("/", "\\")).rstrip("\\").casefold()


def _pattern_ok(tail: str) -> bool:
    """Whether a file name pattern stays inside its folder: no separators and no dot-only or .. parts."""
    return PATTERN.fullmatch(tail) is not None and tail.strip(".") != "" and ".." not in tail


def _path_ok(path: str, home: str) -> bool:
    """Whether a path is the batch folder itself or a pattern of files directly inside it."""
    spelled = norm(path)
    parent, _, tail = spelled.rpartition("\\")
    return spelled == home or (parent == home and _pattern_ok(tail))


def _indented(text: str, mark: str, sha256: str) -> str | None:
    """The text after mark with the harness's two-space indent removed, if the text before mark has the given SHA-256."""
    head, found, body = text.partition(mark)
    if not found or mark in body or hashlib.sha256(head.encode("utf-8")).hexdigest() != sha256:
        return None
    lines = body.split("\n")
    if any(not line.startswith("  ") for line in lines):
        return None
    return "\n".join(line[2:] for line in lines)


def task_text(prompt: str, preamble_sha256: str) -> str | None:
    """The task text inside the workflow harness's preamble, with the harness's two-space indent removed.

    Returns:
        The task text, or None if the prompt does not have the harness's form or its preamble
        differs from the one whose SHA-256 is given.
    """
    return _indented(prompt, HARNESS_MARK, preamble_sha256)


def _user_text(row: dict) -> str:
    """The text of a user message."""
    content = row.get("message", {}).get("content", "")
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))


def prompt_index(rows: list[dict]) -> int | None:
    """The row of the agent's prompt: its first user message, or the next one if the first relays the author's message."""
    users = [k for k, row in enumerate(rows) if row.get("type") == "user" and isinstance(row.get("message"), dict)]
    if not users:
        return None
    if _user_text(rows[users[0]]).startswith(RELAY_START) and len(users) > 1:
        return users[1]
    return users[0]


def relayed(rows: list[dict]) -> int:
    """How many of the author's messages the workflow passed on before the prompt."""
    start = prompt_index(rows)
    before = rows if start is None else rows[:start]
    return sum(
        (row.get("type") == "attachment" and row.get("attachment", {}).get("type") == "queued_command")
        or row.get("type") == "user"
        for row in before
    )


def started(rows: list[dict]) -> str:
    """When the agent got its prompt, from the prompt's own record."""
    k = prompt_index(rows)
    return "" if k is None else str(rows[k].get("timestamp", ""))


def agent_prompt(rows: list[dict]) -> str:
    """The text of the agent's prompt, or an empty string if the transcript has none."""
    k = prompt_index(rows)
    return "" if k is None else _user_text(rows[k])


def prompt_folder(rows: list[dict]) -> str | None:
    """The folder that the agent's prompt names, or None."""
    found = FOLDER_IN_PROMPT.findall(agent_prompt(rows))
    return found[0] if len(found) == 1 else None


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def names_folder(rows: list[dict], folder: str) -> bool:
    """Whether any text in the transcript names the folder, in any spelling of the path."""
    pattern = re.compile(r"(?<![\w.-])" + re.escape(norm(folder)) + r"(?![\w.-])")
    spell = re.compile(r"(?<![\w:.-])/([A-Za-z])/")
    return any(pattern.search(norm(spell.sub(r"\1:/", text))) for row in rows for text in _strings(row))


def project_words_in(rows: list[dict], extras: list[object], words: list[str]) -> list[str]:
    """The project words found anywhere in a transcript and its meta files, case and escapes ignored.

    The field serverClassifierContext is left out: Claude Code keeps it for its safety classifier
    and does not send it to the model.
    """
    wanted = {w: unicodedata.normalize("NFC", w).casefold() for w in words}
    found = set()
    values = [{k: v for k, v in row.items() if k != "serverClassifierContext"} for row in rows] + extras
    for s in _strings(values):
        for form in (s, ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), s)):
            text = unicodedata.normalize("NFC", form).casefold()
            found |= {w for w, folded in wanted.items() if folded in text}
    return sorted(found)


def context_reasons(rows: list[dict], relay_sha256: str) -> list[str]:
    """What reached the agent besides its prompt, tool results and the context Claude Code adds to every agent.

    Before the prompt, the workflow may relay the author's message that started the run, under the
    harness's fixed text, and pass on the author's other messages of the session. The project check
    covers them like the rest of the transcript.
    """
    reasons = []
    start = prompt_index(rows)
    start = len(rows) if start is None else start
    for k, row in enumerate(rows):
        kind = row.get("type")
        allowed = BEFORE_PROMPT_TYPES if k < start else ATTACHMENT_TYPES
        if kind not in ROW_TYPES:
            reasons.append(f"a {kind} record")
        elif kind == "attachment" and row.get("attachment", {}).get("type") not in allowed:
            reasons.append(f"an attachment of type {row.get('attachment', {}).get('type')}")
        elif kind == "user" and k < start:
            if _indented(_user_text(row), RELAY_MARK, relay_sha256) is None:
                reasons.append("a message before the prompt that is not the workflow's relay")
        elif kind == "user" and k > start:
            content = row.get("message", {}).get("content")
            if not isinstance(content, list) or any(
                not isinstance(p, dict) or p.get("type") != "tool_result" for p in content
            ):
                reasons.append("a message after the prompt")
    return reasons


def _listing_ok(command: str, home: str) -> bool:
    """Whether a shell command only lists the batch folder, or a pattern of files in it."""
    if any(c in FORBIDDEN for c in command):
        return False
    words = command.split()
    if not words or words[0].casefold() not in LISTING:
        return False
    paths, k = [], 1
    while k < len(words):
        word = words[k]
        if FLAG.fullmatch(word) and word.casefold() in PATTERN_FLAGS and k + 1 < len(words):
            if not _pattern_ok(words[k + 1].strip("'\"")):
                return False
            k += 2
            continue
        if not FLAG.fullmatch(word):
            paths.append(word.strip("'\""))
        k += 1
    return len(paths) == 1 and _path_ok(paths[0], home)


def _glob_ok(given: dict, home: str) -> bool:
    """Whether a Glob call only matches files directly inside the batch folder."""
    pattern = str(given.get("pattern", ""))
    if given.get("path") is None:
        parent, _, tail = norm(pattern).rpartition("\\")
        return parent == home and _pattern_ok(tail)
    return norm(str(given["path"])) == home and _pattern_ok(pattern)


def tool_calls(rows: list[dict]) -> list[dict]:
    """The agent's tool calls in order, each with its request, whether its result was an error and the result's row."""
    results = {}
    for k, row in enumerate(rows):
        message = row.get("message")
        if row.get("type") == "user" and isinstance(message, dict) and isinstance(message.get("content"), list):
            for part in message["content"]:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    results[part.get("tool_use_id")] = (bool(part.get("is_error")), k)
    calls = []
    for row in rows:
        message = row.get("message")
        if row.get("type") == "assistant" and isinstance(message, dict):
            for part in message.get("content", []):
                if part.get("type") == "tool_use":
                    error, at = results.get(part["id"], (None, None))
                    given = part.get("input", {})
                    calls.append(
                        {"name": part["name"], "input": given, "error": error, "row": at, "request": row.get("requestRef")}
                    )
    return calls


def check_attempt(
    rows: list[dict], meta: dict, extras: list[object], attempt: Attempt, instruction: str, rater: dict
) -> dict:
    """Checks one rating agent's transcript against rater step 4 of the protocol.

    Args:
        rows: The transcript's records.
        meta: The agent's meta file.
        extras: Other files Claude Code keeps for the agent, searched for project words.
        attempt: The planned attempt whose folder the prompt names.
        instruction: The rater instruction, as config/visibility_instruction.txt holds it.
        rater: The rater block of config/visibility.yaml: model, effort, agent_type,
            preamble_sha256 and project_words.

    Returns:
        {"reasons": [...], "ratings": [...], "files_read": n, "tool_calls": n}; the attempt is
        valid when reasons is empty.
    """
    reasons = []
    model, effort, kind = rater["model"], rater["effort"], rater["agent_type"]
    # The meta file's pickedEffortModel can name the session's model instead of the agent's. The
    # model is checked in every reply and every request below.
    if meta.get("agentType") != kind or meta.get("isBuiltIn") is not True:
        reasons.append(f"agent {meta.get('agentType')}, built in {meta.get('isBuiltIn')}")
    replies = [row for row in rows if row.get("type") == "assistant"]
    requests = [row for row in rows if row.get("type") == "api-request"]
    if not replies or not requests:
        reasons.append("no reply or no request in the transcript")
    for row in replies:
        if row.get("message", {}).get("model") != model:
            reasons.append(f"reply on {row.get('message', {}).get('model')}")
        if row.get("effort") != effort or row.get("perTurnEffort", effort) != effort:
            reasons.append(f"reply at effort {row.get('effort')}, {row.get('perTurnEffort')}")
        kinds = {part.get("type") for part in row.get("message", {}).get("content", [])}
        if kinds - CONTENT_TYPES:
            reasons.append(f"reply parts {sorted(kinds - CONTENT_TYPES)}")
    for row in requests:
        params = row.get("params", {})
        if params.get("model") != model or params.get("output_config", {}).get("effort") != effort:
            reasons.append(f"request on {params.get('model')} at {params.get('output_config')}")
        if row.get("querySource") != f"agent:builtin:{kind}":
            reasons.append(f"request from {row.get('querySource')}")

    if task_text(agent_prompt(rows), rater["preamble_sha256"]) != expected_prompt(instruction, attempt.folder):
        reasons.append("prompt differs from the preamble, the instruction and the fixed sentence")
    reasons += context_reasons(rows, rater["relay_sha256"])
    words = project_words_in(rows, extras, rater["project_words"])
    if words:
        reasons.append(f"project text {words}")

    home = norm(attempt.folder)
    calls = tool_calls(rows)
    accepted = [c for c in calls if c["name"] == "StructuredOutput" and c["error"] is False]
    if len(accepted) != 1:
        reasons.append(f"{len(accepted)} accepted replies")
    reply = accepted[0] if len(accepted) == 1 else None
    request_rows = [
        k for k, row in enumerate(rows) if row.get("type") == "api-request" and row.get("id") == (reply or {}).get("request")
    ]
    reply_request = request_rows[0] if len(request_rows) == 1 else -1
    read = set()
    for call in calls:
        name, given = call["name"], call["input"]
        if name == "StructuredOutput":
            continue
        if name == "Read":
            parent, _, file_name = norm(str(given.get("file_path", ""))).rpartition("\\")
            if parent != home or file_name not in {f"{i}.png".casefold() for i in attempt.ids}:
                reasons.append(f"read {given.get('file_path')!r}")
            elif call["error"] is False and call["row"] is not None and call["row"] < reply_request:
                read.add(file_name)
        elif name == "Glob":
            if not _glob_ok(given, home):
                reasons.append(f"glob {json.dumps(given, ensure_ascii=False)}")
        elif name in ("Bash", "PowerShell"):
            if not _listing_ok(str(given.get("command", "")), home):
                reasons.append(f"command {given.get('command')!r}")
        else:
            reasons.append(f"tool {name}")
    unread = [i for i in attempt.ids if f"{i}.png".casefold() not in read]
    if unread:
        reasons.append(f"not seen before the reply {unread}")

    ratings = reply["input"].get("ratings", []) if reply else []
    if not isinstance(ratings, list) or any(not isinstance(r, dict) or not isinstance(r.get("id"), str) for r in ratings):
        reasons.append("a rating without an id")
        ratings = []
    got = [r["id"] for r in ratings]
    if sorted(got) != sorted(attempt.ids):
        reasons.append(f"reply ids {got}")
    if any(r.get("visibility") not in VISIBILITY or r.get("setting") not in SETTINGS for r in ratings):
        reasons.append("a rating outside the protocol's levels")
    return {"reasons": list(dict.fromkeys(reasons)), "ratings": ratings, "files_read": len(read), "tool_calls": len(calls)}


def settle(plan: list[Attempt], results: dict[str, dict]) -> dict[str, int | None]:
    """Which attempt of each batch counts, under rater step 5 of the protocol.

    Args:
        plan: Every planned attempt.
        results: {folder: {"valid": bool, "started": timestamp}} for each attempt that has a transcript.

    Returns:
        {batch: the attempt whose ratings count, or None when both attempts failed}.

    Raises:
        ValueError: If a batch is not settled yet, or the attempts break the protocol: a third
            attempt, a second attempt rated after a valid first one, or a second attempt
            started before the first.
    """
    by_batch: dict[str, dict[int, Attempt]] = {}
    for a in plan:
        if a.attempt not in (1, 2):
            raise ValueError(f"batch {a.batch}: attempt {a.attempt}; the protocol allows two")
        if a.attempt in by_batch.setdefault(a.batch, {}):
            raise ValueError(f"batch {a.batch}: attempt {a.attempt} is planned twice")
        by_batch[a.batch][a.attempt] = a
    settled: dict[str, int | None] = {}
    for batch, attempts in sorted(by_batch.items()):
        first, second = attempts.get(1), attempts.get(2)
        if first is None or first.folder not in results:
            raise ValueError(f"batch {batch} has not been rated")
        if results[first.folder]["valid"]:
            if second is not None and second.folder in results:
                raise ValueError(f"batch {batch}: a second attempt after a valid first one")
            settled[batch] = 1
            continue
        if second is None:
            raise ValueError(f"batch {batch} failed its first attempt and needs its second")
        if second.folder not in results:
            raise ValueError(f"batch {batch}: the second attempt has not been rated")
        if results[second.folder]["started"] <= results[first.folder]["started"]:
            raise ValueError(f"batch {batch}: the second attempt started before the first")
        settled[batch] = 2 if results[second.folder]["valid"] else None
    return settled


def read_plan(path: Path) -> list[Attempt]:
    """The planned attempts from a plan file that step 16 wrote."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    return [Attempt(e["batch"], int(e["attempt"]), e["folder"], tuple(e["ids"])) for e in entries]
