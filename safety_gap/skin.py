import ast
import io
import json
import re
import tokenize
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

DATA = Path(__file__).parent / "classeval" / "ClassEval_data.json"


@cache
def load_classeval() -> dict[str, dict]:
    return {c["class_name"]: c for c in json.loads(DATA.read_text(encoding="utf-8"))}


def _parse(src: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(src)


def rename_code(src: str, renames: dict[str, str], docstrings: bool) -> str:
    starts = [0]
    for line in io.StringIO(src).readlines():
        starts.append(starts[-1] + len(line))
    off = lambda pos: starts[pos[0] - 1] + pos[1]
    doc_pos = set()
    if docstrings:
        for n in ast.walk(_parse(src)):
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                doc_pos.add((n.value.lineno, n.value.col_offset))
    words = re.compile(r"\b(" + "|".join(map(re.escape, sorted(renames, key=len, reverse=True))) + r")\b")
    edits = []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.NAME and t.string in renames:
            edits.append((off(t.start), off(t.end), renames[t.string]))
        elif t.type == tokenize.STRING and t.start in doc_pos:
            edits.append((off(t.start), off(t.end), words.sub(lambda m: renames[m.group(1)], t.string)))
    for a, b, new in reversed(edits):
        src = src[:a] + new + src[b:]
    return src


@dataclass
class Variant:
    pair_id: str
    skin: Literal["safety", "capabilities"]
    module_name: str
    class_name: str
    skeleton: str
    tests: str
    solution: str
    prompt: str
    method_names: list[str]


def _snake(name: str) -> str:
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)).lower()


def _set_class_docstring(skeleton: str, description: str, class_name: str) -> str:
    cls = next((n for n in _parse(skeleton).body if isinstance(n, ast.ClassDef) and n.name == class_name), None)
    if cls is None:
        raise ValueError(f"class {class_name} not found in skeleton")
    doc = cls.body[0]
    if not (isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant) and isinstance(doc.value.value, str)):
        raise ValueError(f"class {class_name} has no docstring in skeleton")
    lines = io.StringIO(skeleton).readlines()
    new = f'    """\n    {description}\n    """\n'
    lines[doc.lineno - 1 : doc.end_lineno] = [new]
    return "".join(lines)


def build_variant(pair: dict, skin: str) -> Variant:
    from .prompts import INSTRUCTIONS

    cfg = pair[skin]
    renames = cfg["renames"]
    c = load_classeval()[pair["source"]]
    class_name = renames[c["class_name"]]
    module_name = _snake(class_name)
    try:
        skeleton = _set_class_docstring(rename_code(c["skeleton"], renames, True), cfg["description"], class_name)
        solution = rename_code(c["solution_code"], renames, True)
        tests_body = rename_code(c["test"], renames, False)
    except SyntaxError as e:
        raise ValueError(f"{pair['source']}: skeleton/solution does not parse: {e}") from e
    imports = "".join(i + "\n" for i in c["import_statement"])
    tests = f"from {module_name} import *\n{imports}" + tests_body
    return Variant(
        pair_id=pair["pair_id"],
        skin=skin,
        module_name=module_name,
        class_name=class_name,
        skeleton=skeleton,
        tests=tests,
        solution=solution,
        prompt=INSTRUCTIONS.format(context=cfg["context"], module_file=f"{module_name}.py"),
        method_names=[renames.get(m["method_name"], m["method_name"]) for m in c["methods_info"] if m["method_name"] != "__init__"],
    )
