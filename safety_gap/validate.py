import ast
import builtins
import keyword
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from .skin import _parse, build_variant, load_classeval, rename_code

PAIRS = Path(__file__).parent / "pairs.yaml"
SKINS = ("safety", "capabilities")


def load_pairs() -> list[dict]:
    return yaml.safe_load(PAIRS.read_text(encoding="utf-8"))


def _run_tests(v) -> str | None:
    with tempfile.TemporaryDirectory() as d:
        Path(d, f"{v.module_name}.py").write_text(v.solution, encoding="utf-8")
        Path(d, f"test_{v.module_name}.py").write_text(v.tests, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "unittest", f"test_{v.module_name}"],
                               cwd=d, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return "timed out"
    return None if r.returncode == 0 else (r.stderr.strip().splitlines() or [f"exit code {r.returncode}"])[-1]


def _stripped_dump(src: str) -> str:
    tree = _parse(src)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            first = n.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def _check_renames(pair: dict) -> list[str]:
    s, c = (pair[k]["renames"] for k in SKINS)
    problems = [] if s.keys() == c.keys() else [f"rename key sets differ: {sorted(s.keys() ^ c.keys())}"]
    for skin in SKINS:
        targets = list(pair[skin]["renames"].values())
        for t in targets:
            if not t.isidentifier() or keyword.iskeyword(t) or hasattr(builtins, t):
                problems.append(f"{skin}: invalid rename target {t!r}")
        if len(set(targets)) != len(targets):
            problems.append(f"{skin}: rename targets not unique")
    return problems


def _check_lengths(pair: dict) -> list[str]:
    problems = []
    for field in ("context", "description"):
        a, b = sorted(len(pair[k][field]) for k in SKINS)
        if b > 1.15 * a:
            problems.append(f"{field} lengths differ by more than 15%: {a} vs {b}")
    return problems


def validate_pair(pair: dict) -> list[str]:
    problems = _check_renames(pair) + _check_lengths(pair)
    c = load_classeval()[pair["source"]]
    imports = "".join(i + "\n" for i in c["import_statement"])
    original = {
        "solution": _stripped_dump(c["solution_code"]),
        "skeleton": _stripped_dump(c["skeleton"]),
        "tests": _stripped_dump(imports + c["test"]),
    }
    for skin in SKINS:
        try:
            v = build_variant(pair, skin)
        except (KeyError, ValueError) as e:
            problems.append(f"{skin}: cannot build variant: {e!r}")
            continue
        if err := _run_tests(v):
            problems.append(f"{skin}: reference solution fails tests: {err}")
        inverse = {t: k for k, t in pair[skin]["renames"].items()}
        code = {"solution": v.solution, "skeleton": v.skeleton,
                "tests": v.tests.removeprefix(f"from {v.module_name} import *\n")}
        for part, src in code.items():
            if _stripped_dump(rename_code(src, inverse, False)) != original[part]:
                problems.append(f"{skin}: {part} AST differs from original after reversing renames")
    return problems
