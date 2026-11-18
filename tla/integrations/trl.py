#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Track a TRL training run against the alignment limit.

Requires the trl extra: pip install "tla[trl]".

    # Once per (base model, reward, prompts): reuse it across a sweep.
    base_rewards = compute_base_rewards(base_model, tokenizer, prompts,
                                        reward_funcs, num_samples_per_prompt=1000)

    trainer = GRPOTrainer(model=..., reward_funcs=reward_funcs, ...)
    trainer.add_callback(
        AlignmentLimitCallback(trainer, prompts, base_rewards, eval_steps=50)
    )
    trainer.train()

Every eval_steps, the callback samples from the policy on the prompts and
logs to Weights & Biases (if it is active) its reward gain and KL from
the base model, next to the alignment limit at that KL.
"""

import io
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import PIL.Image
import torch
from accelerate.utils import gather_object
from transformers import (
    AutoModelForCausalLM,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.integrations import is_wandb_available
from trl.models import unwrap_model_for_generation

from tla import Rewards, compute_limit
from tla.integrations.plot import limit_figure

if is_wandb_available():
    import wandb

logger = logging.getLogger(__name__)

# A TRL reward function: called with prompts= and completions= (lists of
# strings), returns one reward per completion.
RewardFunc = Callable[..., list[float]]


@dataclass
class _Samples:
    """Sampled completions: prompt and completion tokens side by side,
    prompts left-padded, completions padded after the first EOS."""

    prompts: list[str]
    input_ids: torch.Tensor  # (B, prompt_len + completion_len)
    attention_mask: torch.Tensor  # (B, prompt_len + completion_len)
    prompt_len: int
    completion_mask: torch.Tensor  # (B, completion_len), True up to EOS
    completions: list[str]  # decoded, without special tokens


@torch.no_grad()
def _sample(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int,
) -> _Samples:
    """Sample one completion per prompt, at temperature 1 with no top-k or
    top-p truncation, so samples follow the model's own distribution."""
    encoded = tokenizer(
        prompts, return_tensors="pt", padding=True, padding_side="left"
    ).to(model.device)
    output_ids = model.generate(
        **encoded,
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    prompt_len = encoded.input_ids.shape[1]
    completion_ids = output_ids[:, prompt_len:]
    # The first EOS was sampled, so its log-prob counts toward the KL;
    # tokens after it are generation padding and must not.
    is_eos = completion_ids == tokenizer.eos_token_id
    length = torch.where(
        is_eos.any(dim=1), is_eos.int().argmax(dim=1) + 1, completion_ids.shape[1]
    )
    completion_mask = (
        torch.arange(completion_ids.shape[1], device=length.device)[None]
        < length[:, None]
    )
    return _Samples(
        prompts=prompts,
        input_ids=output_ids,
        attention_mask=torch.cat(
            [encoded.attention_mask, completion_mask.long()], dim=1
        ),
        prompt_len=prompt_len,
        completion_mask=completion_mask,
        completions=tokenizer.batch_decode(
            completion_ids.masked_fill(~completion_mask, tokenizer.pad_token_id),
            skip_special_tokens=True,
        ),
    )


@torch.no_grad()
def _sequence_log_probs(model: torch.nn.Module, samples: _Samples) -> torch.Tensor:
    """log model(completion | prompt) of each sample, shape (B,)."""
    device = model.device
    attention_mask = samples.attention_mask.to(device)
    input_ids = samples.input_ids.to(device)
    # Positions must skip the left padding to match those used during
    # generation; otherwise the log-probs are of a shifted sequence.
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
    ).logits[:, samples.prompt_len - 1:-1].float()
    targets = input_ids[:, samples.prompt_len:]
    token_log_probs = (
        logits.gather(2, targets[..., None]).squeeze(2) - logits.logsumexp(dim=2)
    )
    return (token_log_probs * samples.completion_mask.to(device)).sum(dim=1).cpu()


def _score(
    reward_funcs: Sequence[RewardFunc],
    reward_weights: Sequence[float],
    prompts: list[str],
    completions: list[str],
) -> torch.Tensor:
    """Weighted sum of the reward functions, shape (B,), float64."""
    total = torch.zeros(len(prompts), dtype=torch.float64)
    for reward_func, weight in zip(reward_funcs, reward_weights):
        scores = reward_func(prompts=prompts, completions=completions)
        total += weight * torch.tensor(scores, dtype=torch.float64)
    return total


def _check_reward_funcs(reward_funcs: Sequence[RewardFunc]) -> None:
    for reward_func in reward_funcs:
        if isinstance(reward_func, torch.nn.Module) or not callable(reward_func):
            raise TypeError(
                "reward_funcs must be functions called with prompts= and "
                "completions=, got "
                f"{type(reward_func).__name__}. Wrap reward models in a "
                "function and pass it as reward_funcs."
            )


def compute_base_rewards(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    reward_funcs: Sequence[RewardFunc],
    num_samples_per_prompt: int,
    reward_weights: Sequence[float] | None = None,
    max_new_tokens: int = 256,
    batch_size: int = 64,
) -> Rewards:
    """Sample completions of each prompt from the base model and score them.

    The result depends only on the base model, the rewards, and the
    prompts, not on the training run: compute it once (e.g. before a
    hyperparameter sweep), save it with torch.save, and pass it to every
    run's AlignmentLimitCallback. Use the same reward functions and
    max_new_tokens as training (GRPOConfig.max_completion_length).

    Args:
        base_model: The model training starts from.
        tokenizer: Its tokenizer, with a pad token.
        prompts: Prompts, as plain strings.
        reward_funcs: TRL reward functions, as passed to GRPOTrainer.
        num_samples_per_prompt: Completions sampled per prompt. The
            limit is estimated up to KL = log(num_samples_per_prompt),
            so use more samples for runs that drift further.
        reward_weights: Weight of each reward function. Default: 1 each.
        max_new_tokens: Longest completion, in tokens.
        batch_size: Completions sampled at once.

    Returns:
        Rewards of shape (len(prompts), num_samples_per_prompt).
    """
    _check_reward_funcs(reward_funcs)
    if reward_weights is None:
        reward_weights = [1.0] * len(reward_funcs)
    flat_prompts = [p for p in prompts for _ in range(num_samples_per_prompt)]
    rewards = []
    for start in range(0, len(flat_prompts), batch_size):
        samples = _sample(
            base_model, tokenizer, flat_prompts[start:start + batch_size],
            max_new_tokens,
        )
        rewards.append(
            _score(reward_funcs, reward_weights, samples.prompts, samples.completions)
        )
    return Rewards(torch.cat(rewards).view(len(prompts), num_samples_per_prompt))


class AlignmentLimitCallback(TrainerCallback):
    """Log a training run's reward gain and KL next to the alignment limit.

    At the start of training and every eval_steps steps, samples
    num_samples_per_prompt completions of each prompt from the policy and
    logs, averaged over prompts:

        limit/gain:           E_policy[r] - E_base[r]
        limit/kl:             KL(policy || base), sequence-level Monte
                              Carlo estimate, mean of
                              log policy(y|x) - log base(y|x)
        limit/limit_gain:     gain of the alignment limit at that KL
        limit/fraction:       limit/gain / limit/limit_gain
        limit/kl_in_range:    1 if limit/kl is within the KL range of the
                              estimated limit, up to about
                              log(samples per prompt of base_rewards);
                              beyond it, limit/fraction is an upper bound

    and the figure limit/frontier_figure, "Alignment limit": the limit's reward-KL
    curve (dashed) with the policy's (KL, gain) at every evaluation so
    far, a live version of the paper's Fig. 1.

    limit/kl can differ from the trainer's own KL (e.g. GRPO's train/kl):
    the trainer averages its KL over the last logging_steps steps, on that
    window's training batches, while limit/kl is a snapshot of the policy
    at one step, on the same fixed prompts (e.g. held-out test prompts)
    every time. While the KL grows, the trainer's windowed average lags
    behind limit/kl. The estimators differ too: limit/kl is sequence-level,
    while GRPO's KL is a per-token average unless patched to sum over
    tokens.

    The base model's rewards come from base_rewards. Logs go to Weights &
    Biases when a run is active; every evaluation is also appended to
    history. Works with multiple processes (DDP, DeepSpeed ZeRO-3): the
    prompts are split across processes.

    Args:
        trainer: The TRL trainer, e.g. a GRPOTrainer. Add the callback
            with trainer.add_callback after creating the trainer.
        prompts: Plain-string prompts to evaluate on.
        base_rewards: Rewards of base-model completions of prompts,
            row i for prompts[i], e.g. from compute_base_rewards.
        eval_steps: Evaluate every eval_steps training steps.
        num_samples_per_prompt: Policy completions per prompt and
            evaluation. More samples give a less noisy KL estimate.
        ref_model: The base model, or its name, for the KL. Default:
            trainer.ref_model, which GRPOTrainer only has when beta > 0.
        reward_funcs: Reward functions to score the policy with, the
            same as for base_rewards. Default: trainer.reward_funcs.
        reward_weights: Weight of each reward function. Default:
            trainer.reward_weights, or 1 each when reward_funcs is given.
        max_new_tokens: Longest completion. Default:
            trainer.args.max_completion_length.
        batch_size: Completions sampled at once, per process.
        lambdas: KL penalties for the limit; see tla.compute_limit.

    Raises:
        ValueError: if prompts and base_rewards differ in length, or
            there is no reference model.
        TypeError: if a reward function is a model rather than a function.
    """

    def __init__(
        self,
        trainer: Trainer,
        prompts: list[str],
        base_rewards: Rewards,
        eval_steps: int = 50,
        num_samples_per_prompt: int = 8,
        ref_model: PreTrainedModel | str | None = None,
        reward_funcs: Sequence[RewardFunc] | None = None,
        reward_weights: Sequence[float] | None = None,
        max_new_tokens: int | None = None,
        batch_size: int = 64,
        lambdas: torch.Tensor | list[float] | None = None,
    ):
        if len(prompts) != base_rewards.num_queries:
            raise ValueError(
                f"Got {len(prompts)} prompts but base_rewards has "
                f"{base_rewards.num_queries} rows: row i must hold the "
                "base-model rewards of prompts[i]."
            )
        if reward_funcs is None:
            reward_funcs = trainer.reward_funcs
            reward_weights = trainer.reward_weights.tolist()
        elif reward_weights is None:
            reward_weights = [1.0] * len(reward_funcs)
        _check_reward_funcs(reward_funcs)

        self.trainer = trainer
        self.prompts = prompts
        self.eval_steps = eval_steps
        self.num_samples_per_prompt = num_samples_per_prompt
        self.ref_model = ref_model
        self.reward_funcs = reward_funcs
        self.reward_weights = reward_weights
        self.max_new_tokens = max_new_tokens or trainer.args.max_completion_length
        self.batch_size = batch_size
        self.history: list[dict[str, float]] = []

        self._base_mean = base_rewards.mean().double().cpu()
        self.limit = compute_limit(base_rewards, lambdas).aggregate()
        self._warned_out_of_range = False

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        if isinstance(self.ref_model, str):
            # Same dtype and device as the policy, so that only training,
            # not precision or backend, separates the two.
            policy = self.trainer.model
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                self.ref_model, dtype=policy.dtype
            ).to(policy.device).eval()
        elif self.ref_model is None:
            self.ref_model = self.trainer.ref_model
            if self.ref_model is None:
                raise ValueError(
                    "The trainer has no reference model (GRPO with "
                    "beta=0): pass ref_model, the base model or its name."
                )
        self._evaluate(state)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        if state.global_step % self.eval_steps == 0:
            self._evaluate(state)

    def _evaluate(self, state: TrainerState) -> None:
        accelerator = self.trainer.accelerator
        tokenizer = self.trainer.processing_class
        # Every process gets the same number of prompts (padding repeats
        # the last one), so all run the same number of forward passes, as
        # DeepSpeed ZeRO-3 requires. Repeats only add samples to a prompt.
        with accelerator.split_between_processes(
            list(range(len(self.prompts))), apply_padding=True
        ) as prompt_indices:
            flat_indices = [
                i for i in prompt_indices for _ in range(self.num_samples_per_prompt)
            ]

        results = []  # (prompt index, reward, log policy - log base)
        with unwrap_model_for_generation(
            self.trainer.model_wrapped, accelerator
        ) as policy:
            was_training = policy.training
            policy.eval()
            for start in range(0, len(flat_indices), self.batch_size):
                indices = flat_indices[start:start + self.batch_size]
                samples = _sample(
                    policy, tokenizer, [self.prompts[i] for i in indices],
                    self.max_new_tokens,
                )
                # accelerate runs the prepared policy under autocast (e.g.
                # bf16); run the reference the same way, or the precision
                # gap alone shows up as KL.
                with accelerator.autocast():
                    log_ratio = _sequence_log_probs(policy, samples) - _sequence_log_probs(
                        self.ref_model, samples
                    )
                reward = _score(
                    self.reward_funcs, self.reward_weights,
                    samples.prompts, samples.completions,
                )
                results += zip(indices, reward.tolist(), log_ratio.tolist())
            policy.train(was_training)

        results = gather_object(results)
        if not state.is_world_process_zero:
            return

        # Mean over each prompt's samples, then over prompts.
        indices, rewards, log_ratios = zip(*results)
        indices = torch.tensor(indices)
        counts = torch.bincount(indices, minlength=len(self.prompts))
        seen = counts > 0

        def per_prompt_mean(column: tuple[float, ...]) -> torch.Tensor:
            sums = torch.bincount(
                indices,
                weights=torch.tensor(column, dtype=torch.float64),
                minlength=len(self.prompts),
            )
            return sums[seen] / counts[seen]

        gain = (per_prompt_mean(rewards) - self._base_mean[seen]).mean().item()
        kl = per_prompt_mean(log_ratios).mean().item()

        limit_gain = self.limit.gain_at(kl).item()
        max_kl = self.limit.kl.max().item()
        kl_in_range = kl <= max_kl
        if not kl_in_range and not self._warned_out_of_range:
            logger.warning(
                "Policy KL %.2f is beyond the largest KL of the estimated "
                "limit, %.2f: limit/limit_gain is a lower bound and "
                "limit/fraction an upper bound from here on. Use more "
                "samples per prompt in base_rewards to extend the limit.",
                kl, max_kl,
            )
            self._warned_out_of_range = True
        metrics = {
            "limit/gain": gain,
            "limit/kl": kl,
            "limit/limit_gain": limit_gain,
            "limit/fraction": gain / limit_gain if limit_gain > 0 else math.nan,
            "limit/kl_in_range": float(kl_in_range),
        }
        self.history.append({"step": state.global_step, **metrics})
        if self._wandb_active():
            wandb.log({
                **metrics,
                "limit/frontier_figure": self._frontier_chart(),
                "train/global_step": state.global_step,
            })

    def _frontier_chart(self) -> "wandb.Image":
        """The alignment limit (dashed) and the policy's (KL, gain) so far:
        re-logged at every evaluation, W&B shows it with a step slider, a
        live reward-KL plot of the run against the limit."""
        figure = limit_figure(
            self.limit,
            [h["limit/kl"] for h in self.history],
            [h["limit/gain"] for h in self.history],
            title=f"Alignment limit, step {self.history[-1]['step']}",
        )
        # Rendered here: wandb.Image(figure) would need matplotlib.pyplot.
        png = io.BytesIO()
        figure.savefig(png, format="png")
        png.seek(0)
        return wandb.Image(PIL.Image.open(png))

    def _wandb_active(self) -> bool:
        return (
            "wandb" in self.trainer.args.report_to
            and is_wandb_available()
            and wandb.run is not None
        )
