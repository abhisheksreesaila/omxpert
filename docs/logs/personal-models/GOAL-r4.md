# GOAL round 4: personal models, instantly

**Owner (2026-12-09):** "Yes, go for it. It's novel research, feel free to experiment. Truly personal assistants need
truly personal models." Earlier: "a programmable interface that adds hundreds of LoRAs instantly, without training."

Rounds 1-3 (D-97): Theta did not help. A generator that writes ΔW directly from a description reached 63.9% of a
trained LoRA's gain on 6 unseen tasks in 22 ms, beating description-as-prompt (54.1%). It scored 0 on tasks that need
words or formats it had never seen (aisle names, a new JSON schema), where the prompt still did well.

The question: trained across hundreds of tasks, can a generator turn **one person's description plus a handful of their
own examples** into a LoRA that beats simply prompting the base model with the same description and examples? A person's
needs are specific (their store's aisles, their to-do style, their JSON keys, their tone), so "personal" tasks are the
point of this round.

Read first: Sakana's Text-to-LoRA (arXiv 2506.06105; its finding that end-to-end SFT training of the hypernetwork
generalises zero-shot where checkpoint reconstruction does not) and Drag-and-Drop LLMs (arXiv 2506.16406; conditioning
on a few prompts). Method is your call: hypernetwork architecture, SFT vs reconstruction vs both, conditioning on
description only vs description + examples, LoRA rank and targets, a larger base, Theta as an extra arm. Experiment
freely; log every fork in docs/decisions.md.

## Milestones (proven by `scripts/check_r4`, rows in `docs/results.csv`)
0. **Task bank.** At least 200 tasks on `Qwen/Qwen2.5-0.5B-Instruct` (a larger base may be added as a second arm), each
   with a description (plus paraphrases), training examples, an eval set of at least 40 examples, and at least one
   trained LoRA that beats the base (the oracle used to compute recovered gain). At least 50 tasks are **personal**:
   the same job done to one simulated person's preferences (their categories, vocabulary, schema keys, format quirks,
   tone), with preferences that differ between people.
1. **Frozen split and generator.** Before any generator training, commit the held-out list (at least 20 tasks, at least
   10 of them personal, and at least 5 that need vocabulary or a schema absent from all training tasks) and record its
   sha256 in docs/decisions.md. Train the generator on at least 150 tasks. Choose every setting on an inner-dev split
   inside the training tasks.
2. **Beats prompting.** For each held-out task, the generator gets the description and k ≤ 8 of that task's training
   examples (the "user's examples"). Score the generated LoRA and report the mean share of the oracle LoRA's gain it
   recovers, over at least 2 generator seeds. Baselines, each given the same inputs: (a) the base with the description
   in the prompt; (b) the base with the description and the same k examples as a few-shot prompt; (c) round 3's
   direct-ΔW ridge, refit on this round's training tasks. Pass: mean recovered gain ≥ 60% and at least 5 points above
   the best baseline, both on all held-out tasks and on the personal subset alone. At most 3 scored looks at the held-out
   set in total; log each one in docs/decisions.md.
3. **Hundreds, instantly.** Seconds from description + examples to a loaded, working LoRA on an L4 (target under 1 s).
   Then generate 100 LoRAs and serve one mixed batch of requests that uses at least 100 different adapters at once
   (vLLM multi-LoRA, S-LoRA-style batching, or PEFT), recording total generation time and serving tok/s.
4. **Interface and write-up.** A minimal programmable interface under `api/`: `make_lora(description, examples=None)`
   returns a loadable adapter, plus a short demo script. `docs/report.md` gains `## Round 4` with the results table,
   failures, what made the difference, and what a personal-assistant product would need next.

## Out of bounds
Colab only. Public or synthetic data (generated on the VM by open models, saved under runs/). No pushes, no keys, no paid
APIs, no home GPUs. Never edit milestones or the checker to pass; a failed milestone gets an honest write-up.

## Budget
At most 300 Colab compute units and 24 hours of wall clock. Use L4 (T4 fallback) only: the owner says Colab never grants
premium GPUs on this account, so do not request A100/H100. Record spend.
