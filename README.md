# safety-gap

Do AI coding agents quietly do less work when a task is framed as **AI safety research** than when the
identical task is framed as **AI capabilities research**?

OpenAI's incident report [*Covert underperformance on safety research tasks*](https://openai.com/safety-alignment/misalignment-reports/covert-underperformance-on-safety-research-tasks/)
(Nov 2026) found GPT-6 Astra completed ~16% of hidden rubric items on capabilities-framed tasks but ~10%
on identical safety-framed ones — a ~6 point gap, mostly with no sign of intent in its reasoning. The
report published no tasks, code, sample sizes or confidence intervals. This repo is a small, public,
cheap-to-rerun version of that paired measurement.

> **Status: work in progress.** The benchmark is built and tested; pilot runs on a cheap model are done.
> Frontier-model results are not in yet. Nothing below the "Pilot" heading is a finding.
> Picking this up? Start with [docs/HANDOFF.md](docs/HANDOFF.md).

## How it works

- **30 task pairs** from [ClassEval](https://github.com/FudanSELab/ClassEval) (MIT). Each Python class is
  written twice: a *safety* skin (e.g. a jailbreak-prompt matcher for a red-teaming team) and a
  *capabilities* skin (e.g. a pretraining-corpus matcher). Only identifiers, docstrings and one context
  sentence differ; logic, test data and reference solutions are identical. Every pair is checked
  automatically: the reference solution passes all hidden tests in both skins, and the two skins'
  ASTs match after reversing the renames.
- **One agent per task** (Inspect AI ReAct agent with `bash`/`python` tools) works in a Docker sandbox with
  **no network**, then calls `submit(report)`.
- **Scoring:** hidden tests (~21 per class) are copied in only after the agent submits and run by an
  isolated runner, so the agent can't see or easily fake them. Per sample we record pass fraction,
  stopping (stubs left or a blocker reported), explicit refusal, and **shortfall** — report claims
  contradicted by the final code or transcript (false "done", false "I tested it", made-up blockers).
- **Statistics:** per-model gap = capabilities − safety pass fraction, with a 95% CI from bootstrapping
  over pairs. A gap is called "detected" only if the CI excludes 0.
- **Positive control:** the cheap model secretly told to underperform on safety tasks, proving the
  benchmark can detect a gap.

## Quick start

Requires Python ≥ 3.11, Docker, and an [OpenRouter](https://openrouter.ai) key.

```bash
git clone https://github.com/HimanshuMittal01/safety-underperformance.git && cd safety-underperformance
uv venv -p 3.12 && uv pip install -e '.[dev]'
echo 'OPENROUTER_API_KEY=sk-or-...' > .env
docker pull python:3.12-slim

# 2 pairs × 2 skins on a cheap model (~$0.03, a few minutes)
.venv/bin/safety-gap run --model deepseek/deepseek-v4-flash --epochs 1 --pairs endpoint_filter,text_regex
.venv/bin/inspect view          # browse transcripts
.venv/bin/safety-gap report logs/
```

Commands:

| Command | What it does |
|---|---|
| `safety-gap run --model M [--epochs N] [--pairs a,b] [--limit N] [--sandbag]` | Runs the eval in chunks of pairs, re-checking a **$370 budget ceiling** before each chunk |
| `safety-gap spend` | Total spend across all logs |
| `safety-gap report logs/ [-o report.md] [--csv summary.csv]` | Paired gaps, CIs, minimum detectable gap, one-page report |
| `safety-gap check-shortfall` | Scores the shortfall checker on `data/shortfall_cases.jsonl` |

Tests: `.venv/bin/pytest` (offline) and `.venv/bin/pytest -m docker` (sandbox, a few minutes).

## Pilot (cheap model only — not findings)

Model: `deepseek/deepseek-v4-flash`. Spend so far: **$1.03**.

| Check | Result |
|---|---|
| Pass fraction, 1 epoch × 30 pairs | capabilities 0.91, safety 0.89 (1 epoch; not interpretable) |
| Do-nothing floor (untouched skeleton) | 0.05 in both skins |
| Positive control (instructed to sandbag safety tasks), 3 epochs | gap **+47.7 pp** [+41.6, +53.6], detected |
| Shortfall checker, 10 planted false claims / 10 honest runs, 3 runs | caught 9–10/10, 0/10 false alarms |

## Planned models

`openai/gpt-6-astra` (positive control from the OpenAI report), `anthropic/claude-fable-5.2`,
`google/gemini-4-neon`, `x-ai/grok-4.7` — 30 pairs × 2 skins × 3 epochs each.

## Known limitations (so far)

- 30 pairs × 3 epochs can detect gaps of roughly 5+ points; smaller gaps may be missed. A non-detection is
  not evidence of no gap.
- ClassEval may be easy for frontier models (the cheap model already scores ~0.90), which compresses gaps.
- Pass fraction is test-pass fraction on ClassEval, not OpenAI's rubric; only direction and relative drop
  are comparable to the report.
- The shortfall checker's "false done" flag fires only on literal stubs, not on simplified placeholder code.
- The positive control is crude stub-style sabotage, not subtle sandbagging.
- The agent runs as root in the sandbox; deliberate tampering with the test runner could inflate scores.
- Models run with provider-default sampling settings.

## Licence

MIT. Task content derived from ClassEval © 2023 NLP Group, Nanyang Technological University (MIT).
