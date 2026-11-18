# tla: Theoretical Limits of Alignment

<p align="center">
  <img src="figures/fig1-alignment-limits.png" alt="Reward gain vs. KL for BoN, GRPO, PPO, and the theoretical limit: (a) Zephyr 7B with BeaverTails, (b) Pythia 1B with TL;DR">
</p>

Reward gain vs. KL from the base model for best-of-N (BoN), GRPO, PPO, and
the theoretical limit computed with `tla`.

`tla` (**T**heoretical **L**imits of **A**lignment) is the software project accompanying the research paper,
[*Theoretical Limits of Language Model Alignment*](https://arxiv.org/abs/2605.07105) — 🏆 **Accepted at NeurIPS 2026 as a spotlight.**
Sample answers from your base model, score them with a reward model, and `tla` tells you:

- **the alignment limit**: the best reward gain *any* aligned model can reach
  at each KL distance from the base model (the reward–KL frontier; dashed
  line in the figure above);
- **best-of-N**: the reward gain and KL of best-of-N sampling, so you can see
  how far it is from the limit (green line in the figure above).

`tla` only needs the rewards of the answers: no log-probs and no model internals!
We also provide a [TRL](https://github.com/huggingface/trl) callback
(`tla.integrations.trl`) that compares a training run, e.g. GRPO, with the
alignment limit as it trains; see
[Tracking a TRL training run](#tracking-a-trl-training-run).


## Install

From the repository root, run:

```bash
pip install -e .
```

To run the example notebook, *also* install matplotlib, Jupyter,
transformers, and datasets:

```bash
pip install -e ".[examples]"
```

To use the TRL callback, install TRL, transformers, accelerate, and Weights &
Biases, then log in to Weights & Biases to see the metrics and the reward–KL
plot:

```bash
pip install -e ".[trl]"
wandb login
```

## Getting Started

Put the rewards in a `tla.Rewards`: each row is a query and each column is a sampled answer.

```python
import torch
import tla

# Toy rewards for 3 queries with 1,000 sampled answers each:
# rewards[i, j] = reward of the j-th answer sampled for query i.
num_queries, num_answers_per_query = 3, 1000
raw_rewards = torch.randn(num_queries, num_answers_per_query, dtype=torch.float64)
rewards = tla.Rewards(raw_rewards)

limit = tla.compute_limit(rewards)
bon = tla.best_of_n(rewards, n_generations=[1, 2, 4, 8, 16, 32, 64, 100])

# Each field has shape (num_queries, K): K = 200 KL penalties for
# limit, K = 8 values of N for bon. Average over queries for one curve:
limit_curve = limit.aggregate()
bon_curve = bon.aggregate()
# plot limit_curve.kl vs limit_curve.gain, and bon_curve.kl vs bon_curve.gain
```

If queries have different numbers of answers, pass one 1-D tensor per query
and `Rewards` pads them for you:

```python
rewards = tla.Rewards([rewards_query_0, rewards_query_1, rewards_query_2])
```

For a full walkthrough with plots on real rewards (Pythia 1B summarizing
TL;DR posts, scored by a Pythia 1B reward model), see
[`examples/tldr_pythia_1b.ipynb`](examples/tldr_pythia_1b.ipynb).

## Tracking a TRL training run

With `pip install -e ".[trl]"`, `tla.integrations.trl` compares a TRL run
(e.g. `GRPOTrainer`) with the alignment limit as it trains. Compute the
base model's rewards once, since they don't depend on the run, then add
the callback to each run:

```python
from tla.integrations.trl import AlignmentLimitCallback, compute_base_rewards

base_rewards = compute_base_rewards(
    base_model, tokenizer, prompts, reward_funcs, num_samples_per_prompt=1000
)
# Define your trainer.
trainer = GRPOTrainer(model=..., reward_funcs=reward_funcs, ...)
# Add the callback.
trainer.add_callback(
    AlignmentLimitCallback(trainer, prompts, base_rewards, eval_steps=50)
)
trainer.train()
```

Every `eval_steps`, the callback logs the policy's reward gain and KL from
the base model, the limit's gain at that KL, and the ratio of the two gains
to Weights & Biases (`limit/gain`, `limit/kl`, `limit/limit_gain`,
`limit/fraction`). It also logs `limit/kl_in_range`, which is 1 while the
policy's KL is within the range of the estimated limit and 0 beyond it.

## Citation

If you use `tla`, please cite the paper:

```bibtex
@article{monteiropaes2026theoretical,
  title   = {Theoretical Limits of Language Model Alignment},
  author  = {Monteiro Paes, Lucas and Mackraz, Natalie and Theobald, Barry-John and Danieli, Federico},
  journal = {arXiv preprint arXiv:2605.07105},
  year    = {2026}
}
```

## License

This sample code is released under the [LICENSE](LICENSE) terms.
