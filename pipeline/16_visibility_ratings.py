"""Prepares the rating batches of the visibility check and checks each rating agent's transcript.

prepare runs only once the second rater's ratings of every crop on the second rater's list are
saved, and records their SHA-256 in the plan. It copies the crops that
pipeline/15_visibility_sample.py wrote, in rating batches of rating_batch in id order, each to
a new, empty folder <root>/b<batch>_<attempt>, and adds each batch's folder, crop ids and prompt
to <root>/rating_plan.json. The root must lie outside the repository. The first attempt prepares
every batch; a second attempt prepares the batches named with --batches. Every folder and plan
entry is checked before the first is made.

audit reads every agent transcript under the given folders. An agent whose prompt holds the
rating sentence is a rating agent; any other agent is skipped. Each rating agent is checked
against rater step 4 of docs/visibility_protocol.md: the agent type, model and effort of every
reply and request, the prompt, what reached the agent after it, no project text, only listings
and reads of the batch's own folder, every crop seen before the reply, and one reply that rates
each crop of the batch once. It then applies rater step 5: a batch counts on its first attempt
if that is valid, on its second if the first is not, and is left unrated if both fail. A rating
agent whose folder is not in the plan, a second agent for one folder, or any other breach of
step 5 stops the run. The step writes <key-dir>/rating_log.csv, one row per rating agent, and,
once every batch is settled, <key-dir>/ratings_claude.csv. It prints whether each reply was
valid and why not, never the ratings.

Usage:
    python pipeline/16_visibility_ratings.py prepare --root ../rating_runs --attempt 1
    python pipeline/16_visibility_ratings.py audit --plan ../rating_runs/rating_plan.json \
        --transcripts <workflow run folder> [<folder> ...]
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path, PureWindowsPath

import yaml

from skanska_smavatten.rating import (
    PROMPT_MARK,
    Attempt,
    agent_prompt,
    batches,
    check_attempt,
    expected_prompt,
    names_folder,
    norm,
    prompt_folder,
    read_plan,
    relayed,
    settle,
    started,
)
from skanska_smavatten.visibility import read_ratings

REPOSITORY = Path(__file__).resolve().parents[1]
LOG_COLUMNS = (
    "batch",
    "attempt",
    "folder",
    "agent",
    "started",
    "model",
    "effort",
    "valid",
    "files_read",
    "tool_calls",
    "relayed",
    "reason",
)


def prepare(rules: dict, crops: Path, root: Path, attempt: int, chosen: list[str], second: Path, sample: Path) -> None:
    """Copies each batch of this attempt to a new folder and adds it to the plan."""
    root = root.resolve()
    if root.is_relative_to(REPOSITORY):
        raise SystemExit(f"{root} lies inside the repository; the batches go to a folder outside it")
    named = [w for w in rules["rater"]["project_words"] if w.casefold() in str(root).casefold()]
    if named:
        raise SystemExit(f"{root} holds the project words {named}; every prompt names its folder")
    if not second.exists():
        raise SystemExit(f"{second} is missing; the second rater rates and saves before the first batch goes to Claude")
    read_ratings(second, set(json.loads(sample.read_text(encoding="utf-8"))["second_rater"]), complete=True)
    second_sha256 = hashlib.sha256(second.read_bytes()).hexdigest()
    ids = [p.stem for p in crops.glob("v*.png")]
    expected = sum(sum(counts.values()) for counts in rules["sample"].values())
    if len(ids) != expected:
        raise SystemExit(f"{crops} holds {len(ids)} crops, not the {expected} of the sample")
    groups = batches(ids, rules["rating_batch"])
    if attempt == 1 and chosen:
        raise SystemExit("the first attempt prepares every batch; --batches is for the second")
    if attempt == 2 and (not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(groups)):
        raise SystemExit(f"name each batch of the second attempt once with --batches, from {sorted(groups)}")
    instruction = Path(rules["instruction"]).read_text(encoding="utf-8")
    plan_path = root / "rating_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else []
    if any(e["second_rater_sha256"] != second_sha256 for e in plan):
        raise SystemExit(f"{second} has changed since the first batch was prepared")
    targets = chosen or sorted(groups)
    for batch in targets:
        if (root / f"b{batch}_{attempt}").exists() or any(e["batch"] == batch and e["attempt"] == attempt for e in plan):
            raise SystemExit(f"batch {batch}, attempt {attempt} is already prepared; each attempt gets a new folder")
    for batch in targets:
        folder = root / f"b{batch}_{attempt}"
        folder.mkdir(parents=True)
        for crop_id in groups[batch]:
            shutil.copyfile(crops / f"{crop_id}.png", folder / f"{crop_id}.png")
        entry = {"batch": batch, "attempt": attempt, "folder": str(folder), "ids": groups[batch]}
        plan.append(entry | {"prompt": expected_prompt(instruction, str(folder)), "second_rater_sha256": second_sha256})
        plan_path.write_bytes((json.dumps(plan, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        print(f"batch {batch}, attempt {attempt}: {len(groups[batch])} crops in {folder}")


def read_json_lines(path: Path) -> list[dict]:
    """The records of a JSON Lines file."""
    try:
        with path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except (OSError, json.JSONDecodeError) as err:
        raise SystemExit(f"{path} cannot be read ({err}); audit once every agent has finished") from err


def read_text(path: Path) -> str:
    """A text file that Claude Code writes beside a transcript."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as err:
        raise SystemExit(f"{path} cannot be read ({err}); audit once every agent has finished") from err


def audit(rules: dict, plan: list[Attempt], folders: list[Path], key_dir: Path) -> None:
    """Checks every rating agent, settles each batch and writes the log and Claude's ratings."""
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "ratings_claude.csv").unlink(missing_ok=True)
    (key_dir / "rating_log.csv").unlink(missing_ok=True)
    instruction = Path(rules["instruction"]).read_text(encoding="utf-8")
    by_folder = {norm(a.folder): a for a in plan}
    logs, results, ratings, stops = [], {}, {}, []
    transcripts = sorted({p.resolve() for folder in folders for p in folder.rglob("agent-*.jsonl")})
    for transcript in transcripts:
        rows = read_json_lines(transcript)
        named = prompt_folder(rows)
        attempt = by_folder.get(norm(named)) if named else None
        if attempt is None:
            mentioned = [a for a in plan if names_folder(rows, a.folder)]
            if PROMPT_MARK not in agent_prompt(rows) and not mentioned:
                continue
            attempt = mentioned[0] if len(mentioned) == 1 and not named else None
        meta = json.loads(read_text(transcript.with_suffix(".meta.json")))
        prefix = transcript.with_suffix(".prefix.json")
        extras = [meta] + ([json.loads(read_text(prefix))] if prefix.exists() else [])
        start = started(rows)
        row = dict.fromkeys(LOG_COLUMNS, "") | {
            "agent": transcript.stem,
            "started": start,
            "valid": 0,
            "relayed": relayed(rows),
        }
        if attempt is None:
            logs.append(row | {"folder": PureWindowsPath(named).name if named else "", "reason": "no folder of the plan"})
            stops.append(f"{transcript.stem} rates a folder that is not in the plan")
            continue
        row |= {"batch": attempt.batch, "attempt": attempt.attempt, "folder": PureWindowsPath(attempt.folder).name}
        if attempt.folder in results:
            logs.append(row | {"reason": "a second agent for this folder"})
            stops.append(f"{attempt.folder} has two agents; each attempt gets its own folder and agent")
            continue
        check = check_attempt(rows, meta, extras, attempt, instruction, rules["rater"])
        valid = not check["reasons"]
        results[attempt.folder] = {"valid": valid, "started": start}
        ratings[attempt.folder] = check["ratings"]
        replies = [r for r in rows if r.get("type") == "assistant"]
        row |= {
            "model": " ".join(sorted({str(r.get("message", {}).get("model")) for r in replies})),
            "effort": next((r.get("effort") for r in replies), ""),
            "valid": int(valid),
            "files_read": check["files_read"],
            "tool_calls": check["tool_calls"],
            "reason": "; ".join(check["reasons"]),
        }
        logs.append(row)
        print(f"batch {attempt.batch}, attempt {attempt.attempt}: {'valid' if valid else 'not valid: ' + row['reason']}")

    logs.sort(key=lambda r: (str(r["batch"]), str(r["attempt"]), r["started"]))
    with (key_dir / "rating_log.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(logs)
    try:
        if stops:
            raise ValueError("; ".join(stops))
        settled = settle(plan, results)
    except ValueError as err:
        raise SystemExit(f"{err}; wrote only {key_dir / 'rating_log.csv'}") from err
    counted = {a.folder for a in plan if settled[a.batch] == a.attempt}
    rated = sorted((r for f in counted for r in ratings[f]), key=lambda r: r["id"])
    with (key_dir / "ratings_claude.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["id", "visibility", "setting"])
        writer.writerows([r["id"], r["visibility"], r["setting"]] for r in rated)
    unrated = sorted(b for b, a in settled.items() if a is None)
    print(
        f"{len(rated)} crops rated in {len(settled) - len(unrated)} batches; batches unrated after two attempts: {unrated}"
    )


def main() -> None:
    """Runs prepare or audit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config/visibility.yaml"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="copy the batches of one attempt to new folders")
    p.add_argument("--crops", type=Path, default=Path("out/visibility/crops"))
    p.add_argument("--second", type=Path, default=Path("out/visibility/ratings_second_rater.csv"))
    p.add_argument("--sample", type=Path, default=Path("out/visibility_key/sample.json"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--attempt", type=int, choices=(1, 2), required=True)
    p.add_argument("--batches", nargs="*", default=[])
    a = sub.add_parser("audit", help="check the transcripts and write the log and Claude's ratings")
    a.add_argument("--plan", type=Path, required=True)
    a.add_argument("--transcripts", type=Path, nargs="+", required=True)
    a.add_argument("--key-dir", type=Path, default=Path("out/visibility_key"))
    args = parser.parse_args()
    rules = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.command == "prepare":
        prepare(rules, args.crops, args.root, args.attempt, args.batches, args.second, args.sample)
    else:
        audit(rules, read_plan(args.plan), args.transcripts, args.key_dir)


if __name__ == "__main__":
    main()
