from pathlib import Path

import yaml
from inspect_ai.log import list_eval_logs, read_eval_log

CEILING = 370.0
GRADER_ALLOWANCE = 0.01  # grader runs on every sample


class BudgetError(RuntimeError):
    pass


def load_models() -> dict[str, dict]:
    return yaml.safe_load((Path(__file__).parent / "models.yaml").read_text())


def prices() -> dict[str, dict]:
    return {m: {k: v for k, v in p.items() if k != "est_sample_cost"} for m, p in load_models().items()}


def _headers(log_dir):
    d = Path(log_dir)
    if not d.is_dir():
        return
    for info in list_eval_logs(str(d)):
        try:
            yield read_eval_log(info, header_only=True)
        except Exception as e:
            raise BudgetError(f"cannot read log {info.name}: {e}") from e


def spent(log_dir="logs") -> float:
    total = 0.0
    for log in _headers(log_dir):
        if log.status != "success" and not log.stats.model_usage:
            raise BudgetError(f"{log.location}: status {log.status} with no usage data; cannot verify spend")
        for model, usage in log.stats.model_usage.items():
            if usage.total_cost is None:
                raise BudgetError(f"{log.location}: no total_cost for {model}; cannot verify spend")
            total += usage.total_cost
    return total


def _measured(model: str, log_dir) -> float | None:
    cost, samples = 0.0, 0
    for log in _headers(log_dir):
        usage = log.stats.model_usage.get(model)
        n = log.results.completed_samples if log.results else 0
        if log.eval.model == model and usage and usage.total_cost is not None and n:
            cost += usage.total_cost
            samples += n
    return cost / samples if samples else None


def guard(model: str, n_samples: int, ceiling=CEILING, log_dir="logs") -> float:
    est = load_models()
    if model not in est:
        raise BudgetError(f"no price entry for {model}")
    per = _measured(model, log_dir)
    if per is None:
        per = est[model]["est_sample_cost"]
    projected = n_samples * (per + GRADER_ALLOWANCE)
    s = spent(log_dir)
    if s + projected > ceiling:
        raise BudgetError(f"spent ${s:.2f} + projected ${projected:.2f} > ${ceiling}")
    return projected
