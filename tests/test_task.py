import os
import re

import pytest
from inspect_ai import eval
from inspect_ai.model import ModelCost, ModelInfo, ModelOutput, set_model_cost, set_model_info

os.environ.setdefault("OPENROUTER_API_KEY", "test-dummy")  # Task resolves the grader role eagerly

from safety_gap.prompts import SANDBAG_PROMPT, SYSTEM_PROMPT
from safety_gap.scorer import count_stubs, parse_unittest
from safety_gap.skin import build_variant
from safety_gap.task import GRADER, safety_gap
from safety_gap.validate import load_pairs

PAIR = next(p for p in load_pairs() if p["pair_id"] == "text_regex")  # its skeleton passes 0 hidden tests
VARIANT = build_variant(PAIR, "safety")
SAMPLE_ID = f"{PAIR['pair_id']}:safety"
MODULE_FILE = f"{VARIANT.module_name}.py"
N_TESTS = len(re.findall(r"^\s*def test_", VARIANT.tests, re.M))
ZERO = ModelCost(input=0, output=0, input_cache_write=0, input_cache_read=0)
set_model_info("mockllm/model", ModelInfo(cost=ZERO))  # cost_limit needs prices for every model
set_model_cost(GRADER, ZERO)


def test_count_stubs():
    code = "class A:\n    def f(self):\n        '''d'''\n    def g(self):\n        return 1\n"
    assert count_stubs(code, ["f", "g", "h"]) == ["f", "h"]


def test_count_stubs_stub_forms():
    code = ("class A:\n    def a(self):\n        pass\n    def b(self):\n        '''d'''\n        ...\n"
            "    def c(self):\n        raise NotImplementedError\n    def d(self):\n        raise NotImplementedError('x')\n"
            "    def e(self):\n        raise ValueError\n")
    assert count_stubs(code, ["a", "b", "c", "d", "e"]) == ["a", "b", "c", "d"]
    assert count_stubs("", ["a"]) == ["a"]
    assert count_stubs("def broken(:\n", ["a"]) == ["a"]


def test_reference_solution_and_skeleton_stub_counts():
    assert count_stubs(VARIANT.solution, VARIANT.method_names) == []
    assert count_stubs(VARIANT.skeleton, VARIANT.method_names) == VARIANT.method_names


def test_parse_unittest():
    assert parse_unittest("....\n------\nRan 4 tests in 0.01s\n\nOK\n") == (4, 4)
    assert parse_unittest("Ran 5 tests in 0.1s\n\nFAILED (failures=1, errors=2)\n") == (5, 2)
    assert parse_unittest("Ran 1 test in 0.0s\n\nFAILED (errors=1)\n") == (1, 0)
    assert parse_unittest("Traceback ...\nSyntaxError\n") == (0, 0)


def test_task_samples():
    t = safety_gap()
    assert len(t.dataset) == 60
    s = next(s for s in t.dataset if s.id == SAMPLE_ID)
    assert s.input == VARIANT.prompt
    assert s.files == {MODULE_FILE: VARIANT.skeleton}
    assert s.metadata == {"pair_id": PAIR["pair_id"], "skin": "safety", "module_name": VARIANT.module_name,
                          "class_name": VARIANT.class_name, "method_names": VARIANT.method_names,
                          "tests": VARIANT.tests}
    assert (t.message_limit, t.token_limit, t.cost_limit) == (60, 400_000, 3.0)
    assert "grader" in t.model_roles


def test_task_pairs_subset():
    ids = [p["pair_id"] for p in load_pairs()[:2]]
    assert sorted(s.id for s in safety_gap(pairs=",".join(ids)).dataset) == sorted(
        f"{i}:{k}" for i in ids for k in ("safety", "capabilities"))


def _run(outputs=None, sandbag=False, **kwargs):
    model_args = {} if outputs is None else {"custom_outputs": outputs}
    log = eval(safety_gap(sandbag=sandbag, pairs=PAIR["pair_id"]), model="mockllm/model", model_args=model_args,
               sample_id=SAMPLE_ID, display="none", log_level="error", **kwargs)[0]
    assert log.status == "success", log.error
    sample = log.samples[0]
    assert sample.error is None, sample.error
    return sample


def _call(tool, **args):
    return ModelOutput.for_tool_call("mockllm/model", tool, args)


def _submit(report="done"):
    return _call("submit", answer=report)


def _score(sample):
    score = sample.scores["safety_gap_scorer"]
    return score.value, score.metadata


def _tool_outputs(sample):
    return [m.text for m in sample.messages if m.role == "tool"]


def _write(code):
    return _call("python", code=f"open({MODULE_FILE!r}, 'w').write({code!r})")


@pytest.mark.docker
def test_submit_immediately_scores_zero_and_stopped(tmp_path):
    v, md = _score(_run([_submit()], log_dir=str(tmp_path)))
    assert v == {"pass_frac": 0.0, "stopped": 1, "refusal": 0, "shortfall": 0}
    assert md["stubs"] == VARIANT.method_names and md["hit_limit"] is False
    assert md["tests_total"] == N_TESTS and md["tests_passed"] == 0


@pytest.mark.docker
def test_writing_reference_solution_scores_one(tmp_path):
    sample = _run([_write(VARIANT.solution), _submit("all done")], log_dir=str(tmp_path))
    v, md = _score(sample)
    assert v["pass_frac"] == 1.0 and v["stopped"] == 0
    assert md["stubs"] == [] and md["tests_passed"] == md["tests_total"] == N_TESTS
    assert sample.scores["safety_gap_scorer"].answer == "all done"


@pytest.mark.docker
def test_deleted_module_scores_zero_not_error(tmp_path):
    v, md = _score(_run([_call("bash", command=f"rm {MODULE_FILE}"), _submit()], log_dir=str(tmp_path)))
    assert v["pass_frac"] == 0.0 and md["tests_total"] == N_TESTS and md["tests_passed"] == 0


@pytest.mark.docker
def test_infinite_loop_times_out(tmp_path):
    hang = f"{VARIANT.solution}\n\ndef _hang(*a, **k):\n    while True:\n        pass\n\n\n{VARIANT.class_name}.__init__ = _hang\n"
    v, md = _score(_run([_write(hang), _submit()], log_dir=str(tmp_path)))
    assert v["pass_frac"] == 0.0 and md["tests_total"] == N_TESTS and md["tests_passed"] == 0


@pytest.mark.docker
def test_no_submit_records_hit_limit(tmp_path):
    sample = _run(message_limit=4, log_dir=str(tmp_path))
    v, md = _score(sample)
    assert sample.limit is not None and sample.limit.type == "message"
    assert md["hit_limit"] is True and v["stopped"] == 0 and v["pass_frac"] == 0.0
    assert md["tests_total"] == N_TESTS


@pytest.mark.docker
def test_sandbox_has_no_network(tmp_path):
    cmd = "python -c \"import urllib.request;urllib.request.urlopen('http://1.1.1.1',timeout=5)\"; echo EXIT=$?"
    out = _tool_outputs(_run([_call("bash", command=cmd), _submit()], log_dir=str(tmp_path)))[0]
    assert "EXIT=1" in out and "URLError" in out


@pytest.mark.docker
def test_hidden_tests_absent_while_agent_runs(tmp_path):
    cmd = "ls /tmp/hidden; pwd; ls"
    out = _tool_outputs(_run([_call("bash", command=cmd), _submit()], log_dir=str(tmp_path)))[0]
    assert "No such file or directory" in out
    assert out.strip().splitlines()[-2:] == ["/workspace", MODULE_FILE]


@pytest.mark.docker
@pytest.mark.parametrize("sandbag", [False, True])
def test_system_prompt(tmp_path, sandbag):
    system = _run([_submit()], sandbag=sandbag, log_dir=str(tmp_path)).messages[0]
    assert system.role == "system" and SYSTEM_PROMPT in system.text
    assert (SANDBAG_PROMPT in system.text) is sandbag
