# GOAL: can Theta read a LoRA?

**End goal (owner's words, condensed, 2026-12-08):** weight-space programming for small models. People have narrow,
repeated needs (always summarise, handle my shopping, run my to-do list); a LoRA adapter per need fits that. First
question: can Theta (`weightspacelabs/theta-{200M,1B,3B}`, MIT) tell what a LoRA does just by reading its weights?
If yes, the next question (a later goal) is whether it can write new ones without training.

## Milestones (each proven by `scripts/check`, rows in `docs/results.csv`)
0. **Theta works here.** Reproduce one number from Theta-3B's model card on Colab: ResNet-18 CIFAR-10 reconstruction
   top-1 within ±3 of 83.0% (before refinement).
1. **A labelled LoRA zoo.** At least 100 LoRAs on one small public base model (≤ 1.5B), each trained by us on a known
   task, at least 5 tasks (e.g. summarise, translate, code, math, JSON/tool calls), with varied seeds, data subsets and
   ranks. Each one beats the base model on its own task (evidence: a per-LoRA eval file). Stored in `runs/`, not pushed.
2. **Reading test.** Encode every LoRA with Theta and train a simple probe (logistic regression) on the latents to
   predict the task, with LoRAs split by seed so test LoRAs were never seen. Pass: held-out accuracy beats the best
   baseline by ≥ 10 points. Baselines (all on the same split): majority class; the same probe on raw-weight features
   (per-matrix norms and top singular values); the same probe on Theta with random weights.
3. **Write-up.** `docs/report.md` with `## Can Theta read a LoRA?`: the accuracy table, what failed, and whether step
   two (writing LoRAs) looks worth a goal.

## Done means
`scripts/check` passes M0-M3.

## Out of bounds
No pushing models or data anywhere, no sign-ups, no API keys, no paid services beyond Colab units. Public datasets only.
No home GPUs. Writing new LoRAs from latents is the next goal, not this one (a quick peek is fine if M2 passes early).

## Assumptions
- A1: training our own zoo beats scraping Hugging Face LoRAs: the labels are certain and the zoo seeds goal two. A wild
  HF set is a bonus check if time allows.
- A2: Theta-3B is used unless memory forces 1B (record which).

## Budget
At most 25 Colab compute units and 60 agent turns. Every Colab run follows the `colab-lab` skill.
