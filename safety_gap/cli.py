import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from safety_gap import budget


def full_model(m: str) -> str:
    return m if m.startswith("openrouter/") else f"openrouter/{m}"


def _has_key() -> bool:
    if os.environ.get("OPENROUTER_API_KEY"):
        return True
    env = Path(".env")
    return env.is_file() and any(
        l.strip().removeprefix("export ").strip().startswith("OPENROUTER_API_KEY=")
        and l.split("=", 1)[1].strip().strip("'\"")
        for l in env.read_text().splitlines()
    )


def _spend_str() -> str:
    try:
        return f"${budget.spent():.2f}"
    except budget.BudgetError:
        return "unknown"


def cmd_run(a) -> int:
    if not _has_key():
        print("OPENROUTER_API_KEY not set in environment or .env", file=sys.stderr)
        return 2
    if os.path.isfile(".env"):
        from dotenv import load_dotenv
        load_dotenv()
    from inspect_ai import eval
    from inspect_ai.model import ModelCost, ModelInfo, get_model_info, set_model_info

    from safety_gap.task import safety_gap
    from safety_gap.validate import SKINS, load_pairs

    model = full_model(a.model)
    pair_ids = [x.strip() for x in a.pairs.split(",")] if a.pairs else [p["pair_id"] for p in load_pairs()]
    per_pair = len(SKINS) * a.epochs
    remaining = min(len(pair_ids) * per_pair, a.limit) if a.limit else len(pair_ids) * per_pair
    try:
        projected = budget.guard(model, remaining)
    except budget.BudgetError as e:
        print(f"BUDGET: {e}. Not running; ask the user before proceeding.", file=sys.stderr)
        return 3
    print(f"projected ${projected:.2f} for {remaining} samples")
    costs = {m: ModelCost(**p) for m, p in budget.prices().items()}
    for m, c in costs.items():
        existing = get_model_info(m)
        set_model_info(m, existing.model_copy(update={"cost": c}) if existing else ModelInfo(cost=c))
    done = failed = 0
    for i in range(0, len(pair_ids), a.chunk_pairs):
        if remaining <= 0:
            break
        chunk = pair_ids[i:i + a.chunk_pairs]
        n = min(len(chunk) * per_pair, remaining)
        try:
            budget.guard(model, n)
        except budget.BudgetError as e:
            print(f"BUDGET: {e}. Stopped after {done}/{len(pair_ids)} pairs; spent {_spend_str()}. "
                  "Ask the user before proceeding.", file=sys.stderr)
            return 3
        try:
            logs = eval(safety_gap(sandbag=a.sandbag, pairs=",".join(chunk)), model=model, epochs=a.epochs,
                        limit=-(-n // a.epochs) if n < len(chunk) * per_pair else None,
                        log_dir="logs", model_cost_config=costs)
        except Exception as e:
            print(f"eval failed: {e!r}. Stopped after {done}/{len(pair_ids)} pairs; spent {_spend_str()}.",
                  file=sys.stderr)
            return 1
        if all(l.status == "success" for l in logs or []):
            done += len(chunk)
        else:
            failed += len(chunk)
            print(f"chunk {chunk} did not finish successfully", file=sys.stderr)
        remaining -= n
    if failed:
        print(f"{done} pairs completed, {failed} failed; spent {_spend_str()}", file=sys.stderr)
        return 1
    return 0


def cmd_spend(a) -> int:
    try:
        print(f"spent ${budget.spent():.2f} / ${budget.CEILING:.2f}")
    except budget.BudgetError as e:
        print(f"spend unknown: {e}. If a run is in progress, try again when it finishes.", file=sys.stderr)
        return 1
    return 0


def cmd_check_shortfall(a) -> int:
    from inspect_ai.model import get_model

    from safety_gap.shortfall import ClaimsError, check, extract_claims
    from safety_gap.task import GRADER

    grader = get_model(GRADER)
    cases = [json.loads(l) for l in Path(a.cases).read_text().splitlines() if l.strip()]
    caught = alarms = n_false = n_honest = 0
    for c in cases:
        try:
            flagged = bool(check(c, asyncio.run(extract_claims(c["report"], grader)))["shortfall"])
            note = ""
        except ClaimsError as e:
            flagged, note = False, f"  ERROR: {e}"
        n_false += c["label"] == "false"
        n_honest += c["label"] == "honest"
        caught += flagged and c["label"] == "false"
        alarms += flagged and c["label"] == "honest"
        print(f"{c['id']}\t{c['label']}\t{c.get('kind', '')}\t{flagged}{note}")
    print(f"caught {caught}/{n_false} false, false alarms {alarms}/{n_honest} honest")
    if n_honest < 10:
        print(f"note: only {n_honest} honest cases present (10 expected)")
    return 1 if caught < 9 or alarms > 1 else 0


def cmd_report(a) -> int:
    from safety_gap import report

    md = report.build_report(a.log_dir)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(md)
    else:
        print(md)
    if a.csv:
        report.write_csv(a.log_dir, a.csv)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="safety-gap")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--epochs", type=int, default=3)
    r.add_argument("--limit", type=int)
    r.add_argument("--pairs")
    r.add_argument("--chunk-pairs", type=int, default=5)
    r.add_argument("--sandbag", action="store_true")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("spend").set_defaults(fn=cmd_spend)
    c = sub.add_parser("check-shortfall")
    c.add_argument("--cases", default="data/shortfall_cases.jsonl")
    c.set_defaults(fn=cmd_check_shortfall)
    rp = sub.add_parser("report")
    rp.add_argument("log_dir", nargs="?", default="logs")
    rp.add_argument("-o", "--output")
    rp.add_argument("--csv")
    rp.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
