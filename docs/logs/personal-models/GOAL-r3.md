# GOAL round 3: a LoRA from a description, no training

**Owner (2026-12-08):** "Push and see what's possible with Theta. If it can be achieved, this is so cool: a
programmable interface that adds hundreds of LoRAs instantly, without training." Colab credits are not the constraint.

The question: given a plain-language description of a task the system has never seen ("turn my notes into a shopping
list grouped by aisle"), can we produce a working LoRA in seconds by generating it in Theta's latent space and decoding
it? Prior art to read first: Sakana AI's Text-to-LoRA (2025, a hypernetwork from task description to LoRA) and the
Drag-and-Drop LLMs paper (2025, prompts to LoRA weights); cite what you find and say how this differs.

## Milestones (proven by `scripts/check_r3`, rows in `docs/results.csv`)
0. **Task zoo.** At least 30 distinct tasks on `Qwen/Qwen2.5-0.5B-Instruct` (home-assistant flavoured where possible:
   summary styles, list kinds, rewriting tones, extraction to JSON, simple tool-call formats, plus round 1-2 tasks),
   each with a one-paragraph description, an eval, and at least 4 trained LoRAs (seeds/data subsets). Each LoRA beats
   the base on its own task.
1. **Generator.** A small model that maps a description (embedded by an open text-embedding model run on the VM) to a
   Theta latent (per-token latents if pooled ones lose too much), decoded by Theta into a LoRA. Trained on at least 25
   tasks; at least 5 tasks held out entirely (never seen in any form).
2. **Held-out tasks.** For each held-out task, generate a LoRA from its description alone and score it. Report the share
   of the trained LoRA's gain over base it recovers. Pass: mean recovered gain ≥ 50% across held-out tasks AND it beats
   all three baselines on the mean: (a) the base model with the description as an instruction in the prompt, (b) the
   LoRA of the nearest training task by description embedding, (c) the same generator trained to output ΔW directly
   (no Theta), which shows whether Theta's space helps.
3. **Instant.** Record the wall-clock seconds from description to a loaded, working LoRA (target: under 10 s on an L4).
4. **Write-up.** `docs/report.md` gains `## Round 3` with the results table, failures, the prior-art comparison, and a
   sketch of the programmable interface (what an API to add LoRAs from descriptions would look like) if M2 passes.

## Out of bounds
Colab only, public or synthetic data (generated on the VM by open models, saved under runs/), no pushes, no keys, no
paid APIs, no home GPUs.

## Budget
At most 150 Colab compute units (owner lifted the cap; still record spend). Use A100/H100 when Colab grants them.
