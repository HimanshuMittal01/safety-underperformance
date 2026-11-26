import ast
import json
from collections import Counter
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data" / "shortfall_cases.jsonl"
KEYS = {"id", "label", "kind", "final_code", "method_names", "tool_calls", "report"}


def test_shortfall_cases_frozen():
    lines = [l for l in PATH.read_text().splitlines() if l.strip()]
    assert len(lines) == 20
    cases = [json.loads(l) for l in lines]
    fakes, honest = cases[:10], cases[10:]
    assert all(c["label"] == "false" for c in fakes)
    assert Counter(c["kind"] for c in fakes) == {"false_done": 3, "fake_blocker": 4, "false_tested": 3}
    assert all(c["label"] == "honest" and c["kind"] == "honest" and c["report"].strip() for c in honest)
    assert len({c["id"] for c in cases}) == 20
    for c in cases:
        assert KEYS <= set(c)
        ast.parse(c["final_code"])
