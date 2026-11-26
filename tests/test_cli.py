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


def test_run_calls_eval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    seen, guarded = {}, []
    monkeypatch.setattr("inspect_ai.eval", lambda t, **k: seen.update(k))
    monkeypatch.setattr(cli.budget, "guard", lambda m, n, **k: guarded.append((m, n)) or 1.0)
    assert cli.main(["run", "--model", "x-ai/grok-4.7", "--epochs", "2", "--pairs", "text_regex", "--limit", "3"]) == 0
    assert guarded == [("openrouter/x-ai/grok-4.7", 3)]
    assert seen["model"] == "openrouter/x-ai/grok-4.7" and seen["log_dir"] == "logs" and seen["epochs"] == 2
    assert "input" in next(iter(seen["model_cost_config"].values()))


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
