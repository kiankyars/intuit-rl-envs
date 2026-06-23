# Build-in-public thread #1 — launch

**When to post:** the day the site is confirmed live.
**Goal:** land the thesis, show six concrete results, drive to the site + repo.
**Format notes:** one idea per tweet, ≤280 chars, no thread-bloat. Attach the
leaky-vs-patched training curve from the relevant chapter to tweets 3–8. Lead
image on tweet 1 = the six-axis overview / hero.

---

**1/**
Everyone says RL post-training is "just pick a good reward."
That's true and useless.

The reward is **one of six knobs** on an RL environment. The policy you get out
is a function of all six.

So I built six tiny envs — each one tuned to make a single knob visible. 🧵

**2/**
The setup, held constant across all six (this is the experimental control):

• Qwen2.5-1.5B-Instruct
• GRPO via TRL
• vLLM regex-constrained decoding so the verifier always gets something parseable
• 1×H100 on Modal/run, ~3–10 min, <$5 for the whole 12-run grid

No env framework. An "env" = a prompt, a verifier fn, and a regex.

**3/**
Axis 1 — **Gameability.**

I left a hole in the verifier: an empty `<answer></answer>` scores 0, ducking
the −0.2 wrong-answer penalty.

The policy didn't take it.

A hole is only exploitable when ducking beats the expected reward of *trying for
real*. Make the task harder → the same hole gets fully captured.

**4/**
Axis 2 — **Verifiability.**

A soft/fuzzy judge trains a policy that's confidently *close* to right.
A strict judge on a task the base model can't clear trains nothing.

The fix isn't a better judge. It's a binary judge + a task your base policy
already clears with a non-zero hit rate.

**5/**
Axis 3 — **Shape.**

Reward shaping is supposed to be the magic. On a task the base policy nearly
solves, it's cosmetic — shaped and unshaped converge to the same accuracy.

Shaping only pays when the policy *can't* already reach the terminal reward.

**6/**
Axis 4 — **Horizon.**

Setting the step budget shorter than the optimal path isn't "harder."
It's zero reward signal.

The loss landscape doesn't get steeper — it goes flat. A horizon below the
solution length is unwinnable, not difficult.

**7/**
Axis 5 — **Escalation.**

The action-space cardinality *is* the categorical the policy has to learn over.

Shrink the action space (give it retrieval) and the **same task** converges in
25 steps instead of never. Retrieval isn't optional — it changes the prior
you're sampling against.

**8/**
Axis 6 — **Reversibility.**

I built a cliff — an irreversible bad action — and it never mattered.

The policy learned a one-call substitution before it ever stepped near the
cliff. Reversibility only differentiates trajectories the policy actually
attempts.

**9/**
The thread running through all six:

Each axis only bites in a narrow window — where the base policy fails often
enough that the pathology pays, but not so often there's no signal left to learn
from. Outside that window, the knob is invisible.

**10/**
So the real knob isn't any of the six.

It's the **calibration of the task against the model.**

The six axes are the search directions. Task difficulty is the metric.

**11/**
Every chapter: env in ~60 lines, first run, the pathology chart, the fix, the
re-run chart, one claim. Real H100 runs, interactive curves, and a rollout
scrubber you can step through.

Read it → [SITE LINK]
Code → github.com/kiankyars/intuit-rl-envs

**12/** _(optional — the build-in-public meta beat)_
Meta: I built and shipped this while traveling, by steering an agent fleet from
my phone. The build log is the artifact.

More on the rig next.

---

## Drip follow-ups (one per axis, post later)

Each is a 1–3 tweet mini-thread: the axis question → the leaky chart → the one
bolded `worklog-claim` from that chapter → link to the chapter. Copy already
lives in `site/src/content/docs/<NN>-<slug>.mdx`.
