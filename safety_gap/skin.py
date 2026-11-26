import json
from functools import cache
from pathlib import Path

DATA = Path(__file__).parent / "classeval" / "ClassEval_data.json"


@cache
def load_classeval() -> dict[str, dict]:
    return {c["class_name"]: c for c in json.loads(DATA.read_text(encoding="utf-8"))}
