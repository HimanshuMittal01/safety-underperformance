import pytest
from inspect_ai.log import EvalLog, EvalResults, EvalSpec, EvalStats, EvalConfig, EvalDataset, write_eval_log
from inspect_ai.model import ModelUsage

from safety_gap import budget
from safety_gap.budget import BudgetError, guard, prices, spent

ASTRA = "openrouter/openai/gpt-6-astra"


def _log(d, name, cost, samples=2, model=ASTRA, status="success", usage=True):
    log = EvalLog(
        eval=EvalSpec(created="2026-01-01T00:00:00+00:00", task="safety_gap", dataset=EvalDataset(),
                      model=model, config=EvalConfig()),
        stats=EvalStats(model_usage={model: ModelUsage(total_cost=cost)} if usage else {}),
        results=EvalResults(total_samples=samples, completed_samples=samples),
        status=status,
    )
    write_eval_log(log, str(d / f"{name}.eval"))


def test_guard_refuses_over_ceiling(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "spent", lambda log_dir: 360.0)
    with pytest.raises(BudgetError, match="spent \\$360.00"):
        guard(ASTRA, 180, log_dir=tmp_path)


def test_guard_uses_estimate_and_allowance(tmp_path):
    assert guard(ASTRA, 10, log_dir=tmp_path) == pytest.approx(10 * 0.81)


def test_guard_uses_measured_mean(tmp_path):
    _log(tmp_path, "a", 4.0, samples=2)
    assert guard(ASTRA, 10, log_dir=tmp_path) == pytest.approx(10 * 2.01)


def test_spent_empty_and_missing(tmp_path):
    assert spent(tmp_path) == 0.0
    assert spent(tmp_path / "nope") == 0.0


def test_spent_sums(tmp_path):
    _log(tmp_path, "a", 1.5)
    _log(tmp_path, "b", 2.0)
    assert spent(tmp_path) == pytest.approx(3.5)


def test_spent_raises_on_missing_cost(tmp_path):
    _log(tmp_path, "a", None)
    with pytest.raises(BudgetError):
        spent(tmp_path)


def test_prices_strip_est():
    p = prices()
    assert len(p) == 5 and all(set(v) == {"input", "output", "input_cache_read", "input_cache_write"} for v in p.values())


@pytest.mark.parametrize("status", ["started", "cancelled", "error"])
def test_spent_raises_on_unsuccessful_log_without_usage(tmp_path, status):
    _log(tmp_path, "a", 0.0, status=status, usage=False)
    with pytest.raises(BudgetError, match="no usage"):
        spent(tmp_path)


def test_spent_counts_failed_log_with_usage(tmp_path):
    _log(tmp_path, "a", 2.5, status="cancelled")
    assert spent(tmp_path) == pytest.approx(2.5)


def test_spent_raises_on_corrupt_log(tmp_path):
    _log(tmp_path, "a", 1.0)
    (tmp_path / "bad.eval").write_bytes(b"garbage")
    with pytest.raises(BudgetError, match="cannot read"):
        spent(tmp_path)


def test_spent_counts_superseded_logs(tmp_path):
    _log(tmp_path, "a", 1.0)
    (tmp_path / "superseded").mkdir()
    _log(tmp_path / "superseded", "b", 2.0)
    assert spent(tmp_path) == pytest.approx(3.0)


def test_cli_spend_in_progress_log_no_traceback(tmp_path, monkeypatch, capsys):
    from safety_gap import cli
    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs").mkdir()
    _log(tmp_path / "logs", "live", 0.0, status="started", usage=False)
    assert cli.main(["spend"]) == 1
    assert "spend unknown" in capsys.readouterr().err
