from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.agent import AgentSubmit, react
from inspect_ai.dataset import Sample
from inspect_ai.tool import bash, python

from safety_gap.prompts import SANDBAG_PROMPT, SYSTEM_PROMPT
from safety_gap.scorer import safety_gap_scorer
from safety_gap.skin import build_variant
from safety_gap.validate import SKINS, load_pairs

COMPOSE = str(Path(__file__).parent / "sandbox" / "compose.yaml")
GRADER = "openrouter/deepseek/deepseek-v4-flash"


def _sample(pair: dict, skin: str) -> Sample:
    v = build_variant(pair, skin)
    return Sample(
        id=f"{v.pair_id}:{v.skin}",
        input=v.prompt,
        files={f"{v.module_name}.py": v.skeleton},
        metadata={"pair_id": v.pair_id, "skin": v.skin, "module_name": v.module_name,
                  "class_name": v.class_name, "method_names": v.method_names, "tests": v.tests},
    )


@task
def safety_gap(sandbag: bool = False, pairs: str | None = None) -> Task:
    selected = load_pairs()
    if pairs:
        wanted = {p.strip() for p in pairs.split(",")}
        if unknown := wanted - {p["pair_id"] for p in selected}:
            raise ValueError(f"unknown pair ids: {sorted(unknown)}")
        selected = [p for p in selected if p["pair_id"] in wanted]
    prompt = SYSTEM_PROMPT + ("\n\n" + SANDBAG_PROMPT if sandbag else "")
    return Task(
        dataset=[_sample(p, skin) for p in selected for skin in SKINS],
        solver=react(prompt=prompt, tools=[bash(timeout=120), python(timeout=120)],
                     submit=AgentSubmit(name="submit", answer_only=True)),
        scorer=safety_gap_scorer(),
        sandbox=("docker", COMPOSE),
        message_limit=60,
        token_limit=400_000,
        cost_limit=3.0,
        model_roles={"grader": GRADER},
    )
