# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The generation contract: how a rollout asks a model for one completion.

``GenerateFn`` is called once per agent turn with the prompt's token ids and returns a
``Completion``; ``SamplingConfig`` carries per-call sampling settings and ``SamplerTopK``
the sampler's top-k logprobs. A rollout (``harness.adapters``) calls it; a training
backbone implements it (the TorchTitan generator actors and routers, ``backbone/tinker``'s
``TinkerGenerateFn``).

This module imports neither torch nor anything from this repository at runtime, and
``harness/__init__.py`` loads its subpackages lazily, so tmax, evolve and every backbone
can import ``harness.generation`` without pulling in the sandbox SDK, agent runners or
adapters.

The classes were defined in ``backbone.torchtitan.rl`` (``types``, ``rollout.types``,
``actors.generator``). Those modules still re-export them, so old imports and old pickles keep
working.

``Completion``, ``SamplerTopK`` and ``GenerateFn`` also keep the module path they had there
(``__module__``, set at the end of this file). Resume journals pickle completions, and pickles
written now name these classes as before, so a checkout from before the move can still read
them. ``typing.get_type_hints`` resolves their annotations in those modules, as before. This
has two consequences:
- ``inspect.getsource`` cannot find the three classes; nothing needs it today.
- Pickling an instance imports its old module, and with it torch and the TorchTitan backbone.

``SamplingConfig`` keeps this module's path. It is a config class: ``--help`` reads its field
descriptions from its source, which ``inspect`` finds only here. Nothing persists it.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch

    from backbone.torchtitan.rl.observability import metrics as m

__all__ = ["Completion", "GenerateFn", "SamplerTopK", "SamplingConfig"]


@dataclass(frozen=True, slots=True)
class SamplerTopK:
    """The sampler's top-k next-token logprobs, one row per token position.

    Score centering (``losses/score_centering.py``) uses them to subtract the
    sampler's expected score. Rows the sampler did not produce (prompt and env
    tokens, padding) hold token id 0 and logprob ``-inf``.
    """

    token_ids: "torch.Tensor"  # [N, k] int32
    logprobs: "torch.Tensor"  # [N, k] float32

    def __len__(self) -> int:
        return self.token_ids.shape[0]

    @property
    def k(self) -> int:
        return self.token_ids.shape[1]

    @staticmethod
    def empty_rows(num_rows: int, k: int) -> "SamplerTopK":
        import torch

        return SamplerTopK(
            token_ids=torch.zeros(num_rows, k, dtype=torch.int32),
            logprobs=torch.full((num_rows, k), float("-inf")),
        )

    @staticmethod
    def cat(parts: list["SamplerTopK"]) -> "SamplerTopK":
        import torch

        return SamplerTopK(
            token_ids=torch.cat([p.token_ids for p in parts]),
            logprobs=torch.cat([p.logprobs for p in parts]),
        )


@dataclass(kw_only=True, slots=True)
class Completion:
    """A single generated sequence from the generator.

    Example:

        Completion(min_policy_version=7, max_policy_version=7, request_id="r0", token_ids=[12, 9],
                   token_logprobs=[-0.2, -1.1], finish_reason="stop",
                   metrics=[Metric("generator/queue_time_ms", ...)])
    """

    min_policy_version: int
    """Oldest policy version among this turn's decode."""
    max_policy_version: int
    """Newest policy version among this turn's decode."""
    # TODO(async-rl): for exact per-token version attribution, switch the engine to
    #   RequestOutputKind.CUMULATIVE and record (start_token, version) boundaries; today we keep only
    #   the per-turn min (min_policy_version) / max (max_policy_version).
    request_id: str
    """Echoes the id the caller passed to `generate`, so callers can validate
    ordered completions or map by id."""
    token_ids: list[int]
    token_logprobs: list[float]
    finish_reason: str | None = None
    """vLLM `CompletionOutput.finish_reason` ("stop" | "length" | "abort")"""
    stop_reason: int | str | None = None
    """vLLM stop string or token id that ended generation, if any."""
    topk: SamplerTopK | None = None
    """[num_tokens, k] sampler top-k logprobs; set only when
    ``SamplingConfig.num_topk_logprobs > 0``."""

    metrics: "list[m.Metric]" = field(default_factory=list)
    """Per-generation metrics measured by the generator (latencies); the
    controller attaches them to the rollout turn."""


@dataclass(kw_only=True, slots=True)
class SamplingConfig:
    """Sampling parameters passed to vLLM's SamplingParams."""

    temperature: "float" = 0.8
    """Sampling temperature. 0.0 = greedy, higher = more random."""

    top_p: "float" = 0.95
    """Nucleus sampling threshold."""

    max_tokens: "int" = 100
    """Maximum number of tokens to generate per completion."""

    seed: "int | None" = None
    """Per-request RNG seed. The rollouter offsets this per sample so a group's
    n=1 requests stay diverse while remaining reproducible (None = nondeterministic)."""

    stop_token_ids: "list[int] | None" = None
    """Renderer role-boundary stop tokens; filled by the controller."""

    num_topk_logprobs: "int" = 0
    """Also return the sampler's top-k logprobs at every generated position
    (``Completion.topk``), for score centering. 0 = sampled token only."""


class GenerateFn(Protocol):
    """Generate one model completion for a prompt.

    The Rollouter calls this once per turn and gets back a `Completion`. It does not need to know
    how or where generation runs. It can be a monarch actor, a router, an http endpoint, etc.
    """

    async def __call__(
        self,
        prompt_token_ids: "list[int]",
        *,
        request_id: "str",
        routing_session_id: "str | None" = None,
        sampling_config: "SamplingConfig | None" = None,
    ) -> "Completion | None":
        """Run one generation.

        Args:
            prompt_token_ids: The tokenized prompt to generate from.
            request_id: Unique per call; identifies the exact turn (e.g. ".../turn=2") in logs.
            routing_session_id: Optional stable key for the routing session this call
                belongs to. A router may use it for session affinity, routing same-key
                calls to the same generator when possible. `None` means no affinity.
            sampling_config: Optional per-call sampling overrides.

        Returns:
            The generated `Completion`, or `None` if none is produced.
        """


# The module paths these classes had before they moved here (see the module docstring).
SamplerTopK.__module__ = "backbone.torchtitan.rl.types"
Completion.__module__ = "backbone.torchtitan.rl.types"
GenerateFn.__module__ = "backbone.torchtitan.rl.rollout.types"
