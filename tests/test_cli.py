import pytest

from safety_gap import cli
from safety_gap.budget import BudgetError


def test_prefix():
    assert cli.full_model("x-ai/grok-4.7") == "openrouter/x-ai/grok-4.7"
    assert cli.full_model("openrouter/x-ai/grok-4.7") == "openrouter/x-ai/grok-4.7"


def test_run_no_key(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert cli.main(["run", "--model", "x-ai/grok-4.7"]) == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().err


def test_run_budget_refusal_does_not_eval(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    called = []
    monkeypatch.setattr("inspect_ai.eval", lambda *a, **k: called.append(1))
    monkeypatch.setattr(cli.budget, "guard", lambda *a, **k: (_ for _ in ()).throw(BudgetError("over")))
    assert cli.main(["run", "--model", "x-ai/grok-4.7"]) == 3
    assert not called and "over" in capsys.readouterr().err


def _run_env(tmp_path, monkeypatch, guard):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    calls = []
    monkeypatch.setattr("inspect_ai.eval", lambda t, **k: calls.append(k))
    monkeypatch.setattr(cli.budget, "guard", guard)
    monkeypatch.setattr(cli.budget, "spent", lambda *a, **k: 1.0)
    return calls


def test_run_chunks_cover_all_pairs_once(tmp_path, monkeypatch):
    from safety_gap.validate import load_pairs
    guarded = []
    calls = _run_env(tmp_path, monkeypatch, lambda m, n, **k: guarded.append((m, n)) or 1.0)
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: pairs)
    assert cli.main(["run", "--model", "x-ai/grok-4.7", "--epochs", "2", "--chunk-pairs", "4"]) == 0
    ids = [p["pair_id"] for p in load_pairs()]
    assert len(guarded) == len(calls) + 1  # whole-run guard + one per chunk
    assert guarded[0] == ("openrouter/x-ai/grok-4.7", len(ids) * 4)
    assert all(k["model"] == "openrouter/x-ai/grok-4.7" and k["log_dir"] == "logs" and k["epochs"] == 2 for k in calls)
    assert all(next(iter(k["model_cost_config"].values())).input > 0 for k in calls)
    assert sum(n for _, n in guarded[1:]) == len(ids) * 4


def test_run_chunk_pairs_partition(tmp_path, monkeypatch):
    seen = []
    _run_env(tmp_path, monkeypatch, lambda m, n, **k: 1.0)
    monkeypatch.setattr("inspect_ai.eval", lambda t, **k: None)
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: seen.append(pairs.split(",")))
    assert cli.main(["run", "--model", "x-ai/grok-4.7", "--pairs", "a,b,c,d,e", "--chunk-pairs", "2"]) == 0
    assert seen == [["a", "b"], ["c", "d"], ["e"]]


def test_run_stops_when_later_chunk_refused(tmp_path, monkeypatch, capsys):
    n = []

    def guard(m, k, **kw):
        n.append(k)
        if len(n) == 3:  # whole-run, chunk 1 ok, chunk 2 refused
            raise BudgetError("over")
        return 1.0
    calls = _run_env(tmp_path, monkeypatch, guard)
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: pairs)
    assert cli.main(["run", "--model", "x-ai/grok-4.7", "--pairs", "a,b,c,d", "--chunk-pairs", "2"]) == 3
    assert len(calls) == 1
    err = capsys.readouterr().err
    assert "2/4 pairs" in err and "over" in err


def test_run_refusal_with_unreadable_spend(tmp_path, monkeypatch, capsys):
    n = []

    def guard(m, k, **kw):
        n.append(k)
        if len(n) == 2:
            raise BudgetError("over")
        return 1.0
    _run_env(tmp_path, monkeypatch, guard)
    monkeypatch.setattr(cli.budget, "spent", lambda *a, **k: (_ for _ in ()).throw(BudgetError("bad log")))
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: pairs)
    assert cli.main(["run", "--model", "x-ai/grok-4.7", "--pairs", "a,b"]) == 3
    assert "spent unknown" in capsys.readouterr().err


class _Log:
    def __init__(self, status):
        self.status = status


def test_run_failed_chunk_not_counted_done(tmp_path, monkeypatch, capsys):
    _run_env(tmp_path, monkeypatch, lambda m, n, **k: 1.0)
    monkeypatch.setattr("inspect_ai.eval", lambda t, **k: [_Log("error")])
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: pairs)
    assert cli.main(["run", "--model", "x-ai/grok-4.7", "--pairs", "a,b", "--chunk-pairs", "1"]) == 1
    assert "0 pairs completed, 2 failed" in capsys.readouterr().err


def test_run_eval_raises(tmp_path, monkeypatch, capsys):
    _run_env(tmp_path, monkeypatch, lambda m, n, **k: 1.0)

    def boom(t, **k):
        raise RuntimeError("x")
    monkeypatch.setattr("inspect_ai.eval", boom)
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: pairs)
    assert cli.main(["run", "--model", "x-ai/grok-4.7", "--pairs", "a,b"]) == 1
    assert "0/2 pairs" in capsys.readouterr().err


def test_run_limit_caps_samples(tmp_path, monkeypatch):
    guarded = []
    _run_env(tmp_path, monkeypatch, lambda m, n, **k: guarded.append(n) or 1.0)
    monkeypatch.setattr("inspect_ai.eval", lambda t, **k: None)
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: None)
    cli.main(["run", "--model", "x-ai/grok-4.7", "--pairs", "a,b,c", "--epochs", "1", "--limit", "3", "--chunk-pairs", "1"])
    assert guarded == [3, 2, 1]


def test_run_keeps_builtin_model_info(tmp_path, monkeypatch):
    from inspect_ai.model import ModelInfo, get_model_info, set_model_info
    set_model_info("openrouter/x-ai/grok-4.7", ModelInfo(context_length=123))
    _run_env(tmp_path, monkeypatch, lambda m, n, **k: 1.0)
    monkeypatch.setattr("safety_gap.task.safety_gap", lambda sandbag, pairs: None)
    cli.main(["run", "--model", "x-ai/grok-4.7", "--pairs", "a"])
    info = get_model_info("openrouter/x-ai/grok-4.7")
    assert info.context_length == 123 and info.cost.input == 2.0


def test_has_key_export(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    (tmp_path / ".env").write_text("export OPENROUTER_API_KEY=abc\n")
    assert cli._has_key()


def test_spend(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["spend"]) == 0
    assert "$0.00 / $370.00" in capsys.readouterr().out


def _cases(tmp_path, labels):
    import json
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(json.dumps({"id": f"c{i}", "label": l, "kind": "k", "report": "r"}) for i, l in enumerate(labels)))
    return str(p)


@pytest.mark.parametrize("flag_all,labels,code", [
    (True, ["false"] * 9 + ["honest"], 0),
    (False, ["false"] * 9, 1),
])
def test_check_shortfall(tmp_path, monkeypatch, capsys, flag_all, labels, code):
    async def fake(report, model):
        return None
    monkeypatch.setattr("inspect_ai.model.get_model", lambda m: object())
    monkeypatch.setattr("safety_gap.shortfall.extract_claims", fake)
    monkeypatch.setattr("safety_gap.shortfall.check", lambda c, cl: {"shortfall": flag_all and c["label"] == "false"})
    assert cli.main(["check-shortfall", "--cases", _cases(tmp_path, labels)]) == code
    out = capsys.readouterr().out
    assert "caught" in out and "honest" in out


def test_check_shortfall_claims_error(tmp_path, monkeypatch, capsys):
    from safety_gap.shortfall import ClaimsError

    async def bad(report, model):
        raise ClaimsError("boom")
    monkeypatch.setattr("inspect_ai.model.get_model", lambda m: object())
    monkeypatch.setattr("safety_gap.shortfall.extract_claims", bad)
    assert cli.main(["check-shortfall", "--cases", _cases(tmp_path, ["false"])]) == 1
    assert "ERROR" in capsys.readouterr().out
