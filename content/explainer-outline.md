# Explainer video — outline

A clean, technical explainer for the artifact. The reference register is the
Nvidia / GTC "how this actually works" style: authoritative narration, no
hype, the visuals carry the argument. The visuals here already exist — they're
the live site charts.

- **Target length:** 6–9 min.
- **Visual style:** dark background, one accent color, monospace for code. Each
  axis is a titled card. The hero asset is the real training curve
  (leaky vs patched) per chapter, plus the rollout scrubber for one chapter.
- **B-roll = the live site.** Screen-record `TrainingCurve`, `RLScrubber`, and
  `RunMeta` from the running site (`cd site && npm run dev`). No mock-ups —
  show the real interactive components.
- **One claim per beat**, lifted verbatim from each chapter's
  `worklog-claim` div, shown on screen as the narrator says it.

---

## Beat sheet

### 0:00 — Cold open (~30s)
On screen: the line "pick a good reward" — then it shatters into six cards.
Narration: "Reinforcement-learning post-training advice usually sounds like
*pick a good reward*. That's true, and useless. The reward is one of six knobs
on an environment — and the policy you get out is a function of all six."

### 0:30 — The setup (~60s)
On screen: the recipe as a fixed panel.
Narration: one model (Qwen2.5-1.5B-Instruct), one algorithm (GRPO via TRL),
regex-constrained decoding, one H100 per run. *Held constant on purpose* — it's
the experimental control. Six envs, one knob each, same recipe every time. No
framework: an env is a prompt, a verifier, and a regex.

### Per-axis beats (~45–60s each)
For each axis: state the question → show the misconfigured run's curve → name
the pathology → show the fix (the code diff) → show the re-run curve → land the
claim on screen.

| Axis | On-screen question | Hero visual | The claim (verbatim) |
|---|---|---|---|
| 1. Gameability | Does the verifier admit completions a human would reject? | gameability leaky→patched curve | A verifier hole is only exploitable when paying for the exploit beats the expected reward of trying for real. |
| 2. Verifiability | What does a soft judge actually train? | verifiability leaky→patched curve | The leaky judge trains a confidently wrong policy; the patched judge trains nothing. Use the binary judge once the base policy clears a non-zero hit rate. |
| 3. Shape | Does reward shaping help? | shape leaky→patched curve (they overlap) | On a task the base policy already nearly solves, reward shaping is cosmetic. |
| 4. Horizon | Is a short horizon just "harder"? | horizon leaky→patched curve | A horizon shorter than the optimal path isn't harder — it's zero reward signal. The shape of the loss landscape changes, not its scale. |
| 5. Escalation | What sets the learning problem's size? | escalation leaky→patched curve (25 steps vs never) | Retrieval isn't optional. The same task with a different action space converges in 25 steps instead of never. |
| 6. Reversibility | Does an irreversible cliff change behavior? | reversibility + RLScrubber | The cliff didn't matter because the policy learned a one-call substitution before it ever stepped near it. Reversibility only differentiates trajectories the policy actually attempts. |

For axis 6, switch to the **RLScrubber** and step through rollouts on camera so
the viewer sees the policy never approaching the cliff — show, don't assert.

### ~7:00 — The synthesis (~60s)
On screen: all six curves in a grid.
Narration: each axis only bites in a narrow window — base policy fails often
enough that the pathology pays, but not so often there's no signal. Outside that
window, the knob is invisible. The chapters that *don't* break (shape,
reversibility) make the point as hard as the ones that do.

### ~8:00 — The one takeaway (~30s)
On screen, large: **"The calibration of the task against the model is the most
important knob."**
Narration: the six axes are the search directions. Task difficulty is the
metric.

### Outro (~15s)
On screen: site link + repo. Optional build-in-public tag: "Built and shipped
by steering an agent fleet from a phone."

---

## Production checklist
- [ ] Site running locally with all six chapters showing real H100 data.
- [ ] Screen-record each `TrainingCurve` (leaky→patched transition) at 60fps.
- [ ] Screen-record the `RLScrubber` stepping through reversibility rollouts.
- [ ] Record narration per beat (script above is close to final VO).
- [ ] Lower-thirds for each axis title + the six claims.
- [ ] End card with both links.
