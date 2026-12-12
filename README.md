# omxpert

> **An omxlabs research project.** An open experiment, not a product.

**Can a 125B MoE run well on a desktop?** Can we optimise Qwen3.8-Flash-Next (125B mixture of experts, the Qwen 4 preview architecture) for local AI on 2× RTX 3090 (48 GB of GPU memory) + 64 GB RAM, and could smaller setups work too?

**The idea.** Mixture of experts is the baseline now: nearly every new model is one, and each token wakes only a few of its thousands of experts. So why carry every generic expert at full cost? Choose our own experts: keep the ones my work actually uses, specialised and personal, close to the GPU, and make the rest cheap.

## What we tried (latest five days)

[Switch between both benchmark protocols](https://abhisheksreesaila.github.io/omxpert/#runs). One machine, one person’s chats. The Day 11 comparison changes scheduling, placement and kernels together.

| Day | What we tried | Result | Verdict |
|---|---|---|---|
| [Day 11](docs/JOURNEY.md) · Nov 25–26 | Five alternating runs per configuration, two GPUs at 250 W each | 39.2 and 37.7 vs 23.1 tok/s stock, best and stock both scored 60/62, different text | kept |
| [Day 10](docs/JOURNEY.md) · Nov 21–24 | 3-bit cold experts | Higher KL divergence than 25% pruning | dropped |
| [Day 9](docs/JOURNEY.md) · Nov 19–20 | Nightly optimization | No candidate passed the quality checks | rejected |
| [Day 8](docs/JOURNEY.md) · Nov 18 | Set criteria for nightly tests | Frozen evaluation | plan |
| [Day 7](docs/JOURNEY.md) · Nov 16–17 | Mojo expert layer on llama.cpp’s CUDA stream | 49.3 and 53.9 vs 31.9 tok/s pinned the previous night | exploratory |

[All days →](docs/JOURNEY.md)

## Side branch: personal models (Dec 8–9)

Could a home assistant give each person their own small model (a LoRA) from a description and a few examples, in about a second? Four rounds so far ([page](https://abhisheksreesaila.github.io/omxpert/personal-models.html) · [lab notes](docs/logs/personal-models/)).

| Round | What we tried | Result | Verdict |
|---|---|---|---|
| 1 | Can Theta read what a LoRA does? (5 very different tasks) | Theta 97.5%, plain weight stats 100% | too easy |
| 2 | Same with 4 near-identical tasks; blend two skills in Theta's space | Theta 87.5% vs stats 95.8%; blends 0/3 | failed |
| 3 | A LoRA from a description only (6 unseen tasks) | Theta 46.0% · prompt 54.1% · direct weights 63.9% | Theta failed |
| 4 | A LoRA from a description + 8 examples (simulated users, 27 unseen tasks, 16 personal) | 88.9% vs 82.2% for the same examples in the prompt, 0.94 s | promising |

## Biggest gains so far

- **79% vs 44%:** a profile from my own chats; its top 30% of experts serve 79% of picks in new conversations, someone else's coding profile 44% (Day 6). Person and topic both changed.
- **31.9 → 49–54 tok/s decode:** the Mojo expert layer, compared with the prior night’s pinned llama.cpp reference (Day 7).
- **17.7 → 22.2 tok/s decode:** profile + exclusive tiers + CPU while GPU, against stock llama.cpp on held-out chat prompts (Day 6).

Compare results only within each experiment.

## Learn more

[Cover page](https://abhisheksreesaila.github.io/omxpert/) · [Storyboard](https://abhisheksreesaila.github.io/omxpert/journey.html#story) · [Day-by-day journey](docs/JOURNEY.md) · [Mojo explainer](https://abhisheksreesaila.github.io/omxpert-mojo/) · [Lab detail and how to reproduce](docs/LAB_DETAIL.md) · [Prior art](docs/PRIOR_ART.md) · [Open an issue](https://github.com/abhisheksreesaila/omxpert/issues)

Run it with your own history: `omxpert/profile.sh`, then `STACK=pinned omxpert/run.sh`. Details in [LAB_DETAIL.md](docs/LAB_DETAIL.md).

## License

MIT
