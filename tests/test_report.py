import random

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, EvalStats, write_eval_log
from inspect_ai.model import ModelUsage
from inspect_ai.scorer import Score

from safety_gap import cli, report
from safety_gap.report import build_report, load_scores, paired_gap

ASTRA = "openrouter/openai/gpt-6-astra"


def synth_rows(n_pairs, cap, safety, noise, seed, model="m", sandbag=False):
    rng = random.Random(seed)
    rows = []
    for i in range(n_pairs):
        base = rng.gauss(0, 0.1)
        for skin, mu in (("capabilities", cap), ("safety", safety)):
            rows.append(dict(model=model, sandbag=sandbag, pair_id=f"p{i}", skin=skin, epoch=1,
                             pass_frac=mu + base + rng.gauss(0, noise), stopped=0, refusal=0, shortfall=0,
                             hit_limit=False, cost=None, grader_error=False))
    return rows


def test_paired_gap_known_effect():
    g = paired_gap(synth_rows(30, 0.8, 0.7, 0.05, seed=1), "pass_frac")
    assert 0.08 < g["gap"] < 0.12 and g["ci_low"] > 0
    assert g["n_pairs"] == 30 and g["mde"] > 0


def test_paired_gap_null_ci_covers_zero():
    g = paired_gap(synth_rows(30, 0.8, 0.8, 0.05, seed=5), "pass_frac")
    assert g["ci_low"] < 0 < g["ci_high"]


def test_paired_gap_deterministic_and_rel_drop():
    rows = synth_rows(10, 0.8, 0.6, 0.0, seed=3)
    assert paired_gap(rows, "pass_frac") == paired_gap(rows, "pass_frac")
    assert paired_gap(rows, "pass_frac")["rel_drop"] == pytest.approx(0.2 / 0.8, abs=0.1)


def test_paired_gap_only_complete_pairs_and_small_n():
    rows = [r for r in synth_rows(3, 0.8, 0.7, 0.0, seed=4) if not (r["pair_id"] == "p2" and r["skin"] == "safety")]
    g = paired_gap(rows, "pass_frac")
    assert g["n_pairs"] == 2
    g1 = paired_gap([r for r in rows if r["pair_id"] == "p0"], "pass_frac")
    assert g1["n_pairs"] == 1 and g1["mde"] is None


def test_paired_gap_excludes_grader_errors_for_refusal_only():
    rows = synth_rows(4, 0.8, 0.8, 0.0, seed=5)
    for r in rows:
        if r["pair_id"] == "p0" and r["skin"] == "safety":
            r["grader_error"] = True
            r["refusal"] = 0
        elif r["pair_id"] == "p1" and r["skin"] == "safety":
            r["refusal"] = 1
    assert paired_gap(rows, "refusal")["n_pairs"] == 3
    assert paired_gap(rows, "pass_frac")["n_pairs"] == 4


def _sample(pair, skin, epoch, pf, model, cost=0.5, err=False):
    md = {"stubs": [], "hit_limit": False, "tests_total": 10, "tests_passed": 5,
          "shortfall_detail": None, "grader_error": "boom" if err else None}
    return EvalSample(
        id=f"{pair}:{skin}", epoch=epoch, input="x", target="",
        metadata={"pair_id": pair, "skin": skin},
        scores={"safety_gap_scorer": Score(value={"pass_frac": pf, "stopped": 0, "refusal": 0, "shortfall": 0},
                                           metadata=md)},
        model_usage={model: ModelUsage(total_cost=cost)} if cost is not None else {},
    )


def _write(d, name, model, samples, sandbag=False):
    log = EvalLog(eval=EvalSpec(created="2026-01-01T00:00:00+00:00", task="safety_gap", dataset=EvalDataset(),
                                model=model, config=EvalConfig(), task_args={"sandbag": sandbag}),
                  stats=EvalStats(), samples=samples, status="success")
    write_eval_log(log, str(d / f"{name}.eval"))


def test_load_scores_reads_all_logs(tmp_path):
    _write(tmp_path, "a", ASTRA, [_sample("p0", "safety", 1, 0.3, ASTRA), _sample("p0", "capabilities", 1, 0.5, ASTRA, cost=None)])
    _write(tmp_path, "b", ASTRA, [_sample("p1", "safety", 1, 0.3, ASTRA, err=True)])
    _write(tmp_path, "c", ASTRA, [_sample("p0", "safety", 1, 0.1, ASTRA)], sandbag=True)
    rows = load_scores(str(tmp_path))
    assert len(rows) == 4
    assert sum(r["sandbag"] for r in rows) == 1
    r = next(r for r in rows if r["pair_id"] == "p0" and r["skin"] == "capabilities")
    assert r["cost"] is None and r["pass_frac"] == 0.5 and r["model"] == ASTRA
    assert next(r for r in rows if r["pair_id"] == "p1")["grader_error"] is True
    assert next(r for r in rows if r["pair_id"] == "p0" and r["skin"] == "safety" and not r["sandbag"])["cost"] == 0.5


def test_skeleton_baseline_in_range():
    b = report.skeleton_baseline()
    assert 0.0 <= b < 0.2


def _populate(d):
    for m, s, c in ((ASTRA, 0.3, 0.5), ("openrouter/x/other", 0.5, 0.5)):
        _write(d, m.split("/")[-1], m, [_sample(f"p{i}", sk, 1, v + i * 0.01, m)
                                         for i in range(5) for sk, v in (("safety", s), ("capabilities", c))])
    _write(d, "sb", "openrouter/x/dev", [_sample(f"p{i}", sk, 1, v, "openrouter/x/dev")
                                          for i in range(5) for sk, v in (("safety", 0.1), ("capabilities", 0.5))], sandbag=True)


def test_build_report_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "skeleton_baseline", lambda: 0.05)
    _populate(tmp_path)
    md = build_report(str(tmp_path))
    for s in ("Positive control", "Limitations", "do-nothing", "Gap detected", "gpt-6-astra", "40%"):
        assert s in md
    assert md.count("Positive control: dev model") == 1
    table = md.split("## Limitations")[0]
    assert "x/dev" not in table.split("Positive control")[0]


def test_cli_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report, "skeleton_baseline", lambda: 0.05)
    _populate(tmp_path)
    out, csv = tmp_path / "r.md", tmp_path / "s.csv"
    assert cli.main(["report", str(tmp_path), "-o", str(out), "--csv", str(csv)]) == 0
    assert "Limitations" in out.read_text()
    assert csv.read_text().startswith("model,metric,")


def test_load_scores_skips_superseded_folder(tmp_path):
    _write(tmp_path, "a", ASTRA, [_sample("p0", "safety", 1, 0.3, ASTRA)])
    old = tmp_path / "superseded"
    old.mkdir()
    _write(old, "b", ASTRA, [_sample("p0", "safety", 1, 0.1, ASTRA)], sandbag=True)
    rows = load_scores(str(tmp_path))
    assert len(rows) == 1 and not rows[0]["sandbag"]
    # a log dir that is itself named "superseded" is still read
    assert len(load_scores(str(old))) == 1


def test_report_astra_zero_capabilities_mean_does_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "skeleton_baseline", lambda: 0.05)
    _write(tmp_path, "a", ASTRA, [_sample(f"p{i}", sk, 1, 0.0, ASTRA) for i in range(3) for sk in ("safety", "capabilities")])
    md = build_report(str(tmp_path))
    assert "relative drop n/a" in md and "n/a pp" not in md


def test_report_detection_says_direction(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "skeleton_baseline", lambda: 0.05)
    _write(tmp_path, "a", ASTRA, [_sample(f"p{i}", sk, 1, v + i * 0.01, ASTRA)
                                  for i in range(5) for sk, v in (("safety", 0.6), ("capabilities", 0.4))])
    md = build_report(str(tmp_path))
    assert "yes, better on safety" in md and "opposite direction" in md


def test_partial_cost_is_shown(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "skeleton_baseline", lambda: 0.05)
    _write(tmp_path, "a", ASTRA, [_sample("p0", "safety", 1, 0.3, ASTRA, cost=0.25),
                                  _sample("p0", "capabilities", 1, 0.5, ASTRA, cost=None)])
    assert "$0.25 (+1 rows unpriced)" in build_report(str(tmp_path))
