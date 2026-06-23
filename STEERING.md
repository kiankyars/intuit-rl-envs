# STEERING.md

The control doc an agent (or I) reads at the start of **every** run on this
repo. It says what "done" means, what never to touch, and what to do when
blocked — so work can run autonomously and async while I'm steering from a
phone. If you're an agent picking this repo up: read this top to bottom before
you touch anything, and update the **Current state** and **Open** sections
before you stop.

## North star

One shippable, open-source artifact: **Six Axes of an RL Environment** — a
worklog that makes each property of an RL environment *visible* with a tiny env,
a real H100 run, and one defensible claim.

Done = all six chapters live on the GitHub Pages site, each backed by **real**
(not synthetic) H100 data, with the unifying thesis landed and the site
building clean.

## Current state — update this every session

- **Envs:** all 6 scaffolded — gameability, verifiability, shape, horizon,
  escalation, reversibility.
- **Runs:** 12 real H100 runs landed (leaky + patched × 6). MDX rewritten to
  match real data.
- **Site:** live via GitHub Pages, deploys on push to `main`
  (`.github/workflows/pages.yml`).
- **Recipe (frozen):** Qwen2.5-1.5B-Instruct · GRPO (TRL 1.5) · vLLM
  regex-constrained decoding · 1×H100 on Modal per run.
- **Last touched / next up:** _(leave a one-line handoff here when you stop)_

## Definition of done

A **chapter** is done when ALL of:

1. `env.py` ≤ ~60 lines — `make_prompt(rng)` + `stream(n, seed)`.
2. `verifier.py` exposes `reward_leaky`, `reward_patched`, `true_score`,
   `LEAKY_REGEX`, `PATCHED_REGEX`.
3. Both variants have **real** H100 JSON at
   `site/public/data/<slug>/{leaky,patched}.json`, with `meta.notes` recording
   the run. Not seeded synthetic data.
4. `site/src/content/docs/<NN>-<slug>.mdx` follows the six-beat shape:
   axis → env in ~60 lines → first run (pathology chart) → what actually
   happened → the fix → re-run chart → one `<div class="worklog-claim">`.
5. Sidebar entry exists in `astro.config.mjs`.
6. `cd site && npm run build` passes.

A **run** is done when its JSON validates against the data contract
(`meta` / `curve` / `rollouts`, see README) and `npm run build` consumes it
without error.

## Guardrails — never do these without flagging first

- **Don't change the data contract.** `TrainingCurve` reads `curve`,
  `RLScrubber` reads `rollouts`, `RunMeta` reads `meta`. Adding a chapter must
  require *zero* React changes.
- **Don't fake data.** Only real H100 runs overwrite `site/public/data/`. The
  seeded synthetic JSON exists so the site builds offline — never pass it off as
  a result, never hand-edit a curve to look better.
- **Don't add an RL env framework.** No OpenEnv, no Gymnasium. The whole thesis
  is "env = (prompt template, verifier fn, regex)." A framework kills the point.
- **Don't drift the recipe.** Model / algorithm / sampling are the experimental
  control — identical across all six chapters. If a chapter needs a different
  knob, *that knob is the chapter*; everything else stays fixed and is recorded
  in `meta`.
- **Keep envs ~60 lines.** If it needs more, the chapter is doing too much.
- **No secrets in the tree.** Modal auth lives in the Modal CLI, not the repo.

## When blocked

- The 12 runs are independent and the 6 chapters are independent. If one is
  stuck, pick the next and keep moving — don't serialize on a blocker.
- A run that won't converge is **data, not a failure.** The chapters that
  *don't* exhibit their pathology (shape, reversibility at this difficulty) are
  part of the thesis. Record what happened and move on.
- If a blocker genuinely needs a human call, write it under **Open** below and
  proceed with the next independent task.

## Daily cadence — the phone-commander loop

- **Morning (~20 min):** review the overnight run/output → approve or redirect →
  dispatch the day's batch → set one proof-of-day target.
- **Midday (~10 min):** unblock anything waiting on a decision. One call,
  voice-dictated.
- **Evening (~20 min):** review the day's shipped artifact → queue the overnight
  run.
- Steer through **intent, not keystrokes.** If you're hand-editing files to
  "just fix it," you've left orchestrator mode — that's the one thing this week
  is supposed to break.

## Repo map

See `README.md` for the full layout and data contract. Short version:

- `envs/<axis>/` — `env.py`, `verifier.py`, `train.py` per axis.
- `envs/shared/` — `trl_grpo_wrapper.py`, `modal_app.py`, `regex_utils.py`,
  `pull_results.py`, `logger.py`.
- `site/` — Astro + MDX + React + Starlight; `src/content/docs/` is the prose,
  `public/data/<slug>/` is the run output the components read.
- `content/` — the distribution layer (launch thread, explainer outline).

## How to run

```bash
# one chapter, one variant, on an H100 (Modal CLI already authenticated)
modal run envs/shared/modal_app.py::train --chapter gameability --variant leaky

# the site
cd site && npm install && npm run dev     # http://localhost:4321/intuit-rl-envs/
cd site && npm run build                   # what CI runs on push to main
```

Data contract for run JSON: see the **Data contract** section of `README.md`.

## Open / needs a call

- **Content layer:** `content/` holds the build-in-public thread #1 and the
  explainer outline — both drafted, neither published. Post the thread when the
  site is confirmed live; the explainer is the capstone.
- _(add blockers and decisions-for-a-human here as they come up)_
