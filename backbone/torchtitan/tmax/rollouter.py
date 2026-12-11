# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Terminal-agent rollouter for AI2 tmax tasks.

Forked from ``swe_r2e/rollouter.py`` (same shape: open an adapter session, boot a
fresh sandbox, run an agent harness against the adapter, then grade and stamp the
reward). The harness is picked per run (``TMAX_AGENT``, see ``harnesses.py``; the
default is Terminus-2). An in-process harness keeps the swe_r2e host_loop
transport: the agent brain runs on the controller and each action is dispatched to
the Daytona sandbox via ``sb.exec``. tmax specifics:

  1. Run the agent as ROOT. tmax tasks write to system paths (``/logs``,
     ``/output``, ``/home/user``, ``/app``). ``_RootSandbox`` forces every sandbox
     call to ``user="root"``.
  2. Honor the per-task ``workdir`` (best-guessed at data-prep time; /home/user,
     /app, or /workspace).
  3. Grade in place on the SUBMIT MARKER only: the tmax verifier inspects the
     container's live filesystem, so ``grade_tmax`` uploads the verifier into the
     agent's own sandbox and runs ``bash /tests/test.sh``. A rollout that never
     submits scores 0 (matches the env: tests run only on submit).

The standard scoring + advantage path is unchanged: the grade is stamped on the
last turn's ``env_rewards`` (key ``tmax_reward``) and read back by ``RewardTMax``.

Knobs read from env (the launcher sets these; see ``submit_swe_tmax_9b.sh``):
  ``SHIM_BIND_HOST`` / ``SHIM_PORT``  adapter bind address (default 127.0.0.1:18001)
  ``SWE_TIME_BUDGET_SEC``             per-agent wallclock (default 1900)
  ``TMAX_EVAL_TIMEOUT_SEC``           verifier (test.sh) run timeout, applied to
                                      TRAINING and validation rollouts alike
                                      (default 600)
  ``SWE_MAX_CONTEXT_LEN``             model context budget for the adapter session
  ``SWE_EVAL_MAX_CONTEXT_LEN``        the same budget for validation rollouts only
                                      (default: SWE_MAX_CONTEXT_LEN)
  ``SWE_ROLLOUT_CONCURRENCY``         concurrently-active rollouts (default 16)
  ``TMAX_TURN_MAX_TOKENS``            per-turn generation cap, but only where a
                                      recipe reads it into the generator's
                                      SamplingConfig -- that config is what bounds
                                      generation, NOT the ``max_tokens`` a harness
                                      puts in the request body, which the adapter
                                      ignores
  ``TMAX_CTRF_DIAGNOSTICS``           read the verifier's per-test CTRF report for
                                      metrics ONLY (default off; costs one extra
                                      sandbox read per graded rollout and never
                                      moves reward)
  ``SWE_REWARD_DENSE``                NOT read here: config_registry maps =1 to
                                      ``Config.reward_mode="dense"``, which reads
                                      that same report AS the reward. It travels as
                                      a config field so a run records what its
                                      reward meant.
  ``SWE_ROLLOUT_RECORDS``             write every training rollout to the run's
                                      ``rollouts/`` (default 1)
  ``SWE_ROLLOUT_RECORD_WRITE_THREAD`` write those records from a worker thread,
                                      so a slow mount does not stall the event
                                      loop (default 1; =0 writes on the loop)
  ``SWE_EVOLUTION_SIGNALS``           write an eligible training group to the
                                      run's ``signals/`` (default 1)
  ``TMAX_PANE_DUMP``                  =1 files the Terminus terminal transcript
                                      beside the rollout record (default off:
                                      up to 8 MiB per rollout)

The three above write under ``TRL_RUN_DIR`` (``layout.Run``) and nowhere else;
with it unset they write nothing. LAYOUT.md is the contract for what they write.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import json
import logging
import math
import os
import re
import shlex
import socket
import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from renderers import Message, Renderer

from backbone.torchtitan.rl.environment import TokenEnv
from tmax import harbor_env, layout, rollout_record
from backbone.torchtitan.tmax.data import (
    is_reinserted,
    TMaxDataset,
    TMaxSample,
)
from backbone.torchtitan.tmax.env import TMaxEnv
from tmax.grading import (
    capture_net_state,
    capture_start_state,
    ctrf_pass_fraction,
    grade_separate,
    separate_collect_budget_sec,
    grade_tmax,
    harness_disk_fault,
    read_ctrf_report,
    seed_workspace,
)
from tmax.harnesses import (
    DEFAULT_HARNESS,
    HarnessSpec,
    resolve_harness,
)
from tmax.integrity_baseline import capture_baseline
from backbone.torchtitan.tmax.rubric import RewardTMax, TMAX_REWARD_KEY
from tmax.self_destruct import (
    last_turn_commands,
    match_self_destruct,
)
from harness import (
    AgentTask,
    AnthropicAdapter,
    boot_agent_sandbox,
    CapturedTurn,
    get_agent,
    Sandbox,
    SandboxIssue,
    SandboxIssueTracker,
    SandboxLogContext,
)
from harness.agents.spec import FORMAT_ERROR_CATEGORIES
from harness import controller_profile as _profile
from backbone.torchtitan.rl.observability import metrics as m
from backbone.torchtitan.rl.rollout.advantage import AdvantageEstimator
from backbone.torchtitan.rl.rollout.rollouter import Rollouter, sample_seed
from backbone.torchtitan.rl.rollout.types import (
    GenerateFn,
    is_scored,
    Rollout,
    RolloutGroup,
    RolloutStatus,
    RolloutTurn,
)
from backbone.torchtitan.rl.rubrics import Rubric
from backbone.torchtitan.rl.types import RolloutTurnID

if TYPE_CHECKING:
    # Type-only: importing the generator module pulls in vLLM at import time.
    from backbone.torchtitan.rl.actors.generator import SamplingConfig

logger = logging.getLogger(__name__)


_FINISH_REASONS = (
    "submit",
    "hit_max_turns",
    "hit_time_budget",
    # The history filled the model's context before the agent was done. Distinct
    # from hit_max_turns (it had episodes left) and from error (nothing broke).
    "hit_context_limit",
    "stopped_early",
    "terminal_exited",
    "error",
    # The agent filled its own sandbox disk (see _run_agent_rollout); scored 0.
    "disk_exhausted",
    # The agent's last command killed its own sandbox (see self_destruct); scored 0.
    "sandbox_destroyed",
    # Training only: the sandbox failed mid-episode with no rule match and no
    # platform signature (see _SCORE_AGENT_STAGE_FAILURES); scored 0.
    "sandbox_failed",
    # A strict environment rule ended the episode on the offending turn, ungraded
    # (TMaxRollouter.Config.strict_opening, format_streak_limit). "truncated" came
    # from a strict per-turn truncation rule that no longer exists; kept so older
    # records still read as rule-terminated.
    "format_error",
    "truncated",
)

# Finish reasons that mean a strict rule, not the task, ended the episode. Such a
# rollout trains with reward 0 but says nothing about how hard the task is, so it
# is kept out of the evolution signal and is never shadow-graded.
_RULE_TERMINATED_REASONS = frozenset({"format_error", "truncated"})


def _harness_metrics(
    group_id: int, sample: TMaxSample, agent: str, rollouts: list[Rollout]
) -> list[m.Metric]:
    """A validation group's reward and pass@k, keyed by eval set (when the row
    names one) and harness, so one pass over a file that pairs tasks with several
    harnesses reports each pairing on its own. Emitted as ``rollout/harness/...``;
    the controller re-keys a validation group's ``rollout/`` metrics to
    ``validation/``. Scored as ``validation_reward`` is: an infra-failed or
    unscored trial counts as 0."""
    if group_id >= 0 or not rollouts:
        return []
    scores = [
        r.reward
        if r.reward is not None
        and math.isfinite(r.reward)
        and not r.diagnostics.get("infra_failed", False)
        else 0.0
        for r in rollouts
    ]
    eval_set = sample.eval_set
    key = (
        f"rollout/harness/{eval_set}/{agent}"
        if eval_set
        else f"rollout/harness/{agent}"
    )
    return [
        m.Metric(f"{key}/reward", m.Mean(sum(scores) / len(scores))),
        m.Metric(f"{key}/pass_at_k", m.Mean(max(scores))),
    ]


# See TMaxRollouter.Config.reward_mode.
_REWARD_MODES = frozenset({"sparse", "dense"})

# Script drift in the policy's own output: CJK / Arabic / Hangul / Thai / kana
# tokens inside English reasoning and code. A Latin letter touching a CJK
# character is the in-word form that legitimate Chinese text (copied from a task
# file) rarely produces.
_NON_LATIN_RE = re.compile(
    "[\u4e00-\u9fff\u0600-\u06ff\uac00-\ud7af\u0e00-\u0e7f\u3040-\u30ff]"
)
_LATIN_CJK_ADJACENT_RE = re.compile("[A-Za-z][\u4e00-\u9fff]|[\u4e00-\u9fff][A-Za-z]")

# Canonical RTS check names (``test_check_01_required_evidence`` and its shorter
# variants), matched as substrings of the CTRF test names. They separate "wrong
# answer" (final_semantics) from "right answer via a shortcut" (no_shortcut), which
# the binary reward cannot. Corpora that do not use this template (e.g. TB2.1)
# simply match nothing and the per-check metrics drop out.
_CTRF_CHECK_KEYS = (
    "required_evidence",
    "intermediate_artifact",
    "final_semantics",
    "no_shortcut",
)

_DISK_ISSUE_KINDS = {
    "command_disk_exhausted",
    "session_disk_exhausted",
}


def _disk_events(issue_tracker: SandboxIssueTracker) -> int:
    counts = issue_tracker.counts
    return sum(counts.get(kind, 0) for kind in _DISK_ISSUE_KINDS)


_TRANSPORT_ISSUE_KINDS = {
    "command_logs_failed",
    "command_logs_missing",
    "command_logs_retry",
    "command_output_failed",
    "command_output_missing",
    "command_output_retry",
    "command_recovery_query_failed",
    "command_status_fallback",
    "command_status_invalid",
    "command_status_query_failed",
    "command_status_recovered",
    "command_status_timeout",
    "container_ip_retry",
    "delete_failed",
    "delete_retry",
    "exec_failed",
    "execute_missing_command_id",
    "execute_response_recovered",
    "execute_response_unconfirmed",
    "execute_submit_retry",
    "file_upload_failed",
    "file_upload_retry",
    "heartbeat_retry",
    "poll_transient",
    "sandbox_lost",
    "session_cleanup_failed",
}
_PROVISION_ISSUE_KINDS = {
    "create_failed",
    "create_retry",
    "provision_failed",
    "provision_retry",
    "session_create_failed",
    "session_create_retry",
}
_TIMEOUT_ISSUE_KINDS = {
    "command_status_timeout",
    "command_timeout",
}


# debconf's frontend set to Noninteractive before the agent starts, as Docker images
# commonly do. Otherwise an apt install that pulls in tzdata waits on a "Geographic
# area" prompt hidden behind the model's `| tail`; the model interrupts it, and the
# half-configured dpkg then breaks the verifier's own apt-get too. Images without
# debconf skip it.
_NONINTERACTIVE_DEBCONF = os.environ.get("TMAX_NONINTERACTIVE_DEBCONF", "1") == "1"
# Score a sandbox the agent's own last command destroyed as 0 instead of masking it
# as infra (self_destruct.py); 0 restores the mask.
_SCORE_SELF_DESTRUCT = os.environ.get("TMAX_SCORE_SELF_DESTRUCT", "1") == "1"
# Record the sandbox's network config before the agent runs, so a verifier that
# fails on the network is unscored only when the agent did not break it
# (grading.verifier_net_guard). 0 trusts every such failure: unsafe for training.
_VERIFIER_NET_GUARD = os.environ.get("TMAX_VERIFIER_NET_GUARD", "1") != "0"
# Training only: score 0 any other sandbox failure during the agent stage after a
# completed turn. Failures no rule matches are still mostly the agent's doing
# (libc or libz moved away, `rm -rf /tmp/*` taking the tmux socket, its own
# shell's pid in a kill list, `cp -r /usr /dev/shm`) or a task outgrowing its
# sandbox; losses with a benign last command are rare. 0 restores the mask.
_SCORE_AGENT_STAGE_FAILURES = (
    os.environ.get("TMAX_SCORE_AGENT_STAGE_FAILURES", "1") == "1"
)
# Errors that are the platform's or the harness's whatever the agent did: Daytona
# API throttling or 5xx, a dead Monarch actor, and tmux refusing an over-long
# key delivery.
_PLATFORM_FAILURE = re.compile(
    r"\b(?:429|50[0-4])\b|Throttler|Too Many Requests|rate limit|Unauthorized"
    r"|ActorError|SupervisionError|command too long",
    re.I,
)
# Agent-stage only (not _setup_build_error, where a container that never gets an
# IP can be the image's fault): Daytona losing the sandbox (no container IP,
# deleted, marked lost by the harness) and the unfreeze-guarded key delivery
# failing with the tmux server still reachable. Checked after self_destruct, so
# a sandbox the agent's own command killed is still scored 0. A send failure
# that says the server or socket is gone keeps the existing scoring, like
# TerminalUnavailable: nothing there says whether the agent did it.
_SANDBOX_GONE_FAILURE = re.compile(
    r"failed to resolve container IP|no IP address found"
    r"|sandbox \S+ is no longer available|not found \(it has been deleted\)"
    r"|sandbox has been deleted",
    re.I,
)
_UNFREEZE_SEND_FAILURE = re.compile(
    r"failed to send non-blocking keys:.*__torchtitan_unfreeze__", re.S
)
_TMUX_CONNECTION_GONE = re.compile(
    r"no server running on |error connecting to |failed to connect to server"
    r"|server exited unexpectedly"
)


def _agent_stage_platform_reason(error: str) -> str | None:
    """Why an agent-stage error is the platform's or the harness's, so the
    rollout stays masked instead of being scored 0 (_SCORE_AGENT_STAGE_FAILURES):
    ``platform_api``, ``sandbox_gone`` or ``unfreeze_send``; None otherwise."""
    if _PLATFORM_FAILURE.search(error):
        return "platform_api"
    if _SANDBOX_GONE_FAILURE.search(error):
        return "sandbox_gone"
    if _UNFREEZE_SEND_FAILURE.search(error) and not _TMUX_CONNECTION_GONE.search(
        error
    ):
        return "unfreeze_send"
    return None


# Masks that mean the sandbox (or its terminal) died, which the agent can cause
# by filling its memory. Such a death with memory evidence stays scored 0;
# masking it would let the policy dodge a negative advantage by OOMing.
_PLATFORM_MASK_REASONS = ("platform_api", "sandbox_gone", "unfreeze_send")
_DEATH_MASK_REASONS = frozenset({"sandbox_gone", "unfreeze_send"})
_MEMORY_NEAR_LIMIT = 0.95
# A heredoc body is file content, not commands (as self_destruct._HEREDOC).
_HEREDOC_BODY = re.compile(
    r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)(?:^|\n)\s*\2\s*(?:\n|$)", re.S
)
_MEMORY_MARKS = re.compile(
    r"out of memory|cannot allocate memory|MemoryError|oom[-_ ]?kill", re.I
)


async def _late_resource_probe(sandbox) -> dict:
    """``_resource_probe`` right after an agent-stage death, bounded: a sandbox
    that is already gone answers with an error, not a hang."""
    try:
        return await asyncio.wait_for(
            _resource_probe(sandbox), timeout=_RESOURCE_PROBE_SEC + 5
        )
    except Exception as e:  # noqa: BLE001 -- the record carries the failure
        return {"error": f"{type(e).__name__}: {e}"[:200]}


def _memory_death_evidence(
    resource_probe: Mapping[str, dict], captured: list[CapturedTurn]
) -> str | None:
    """What says the agent filled the sandbox's memory before it died, or None.

    A cgroup OOM kill since boot or a working set (usage minus inactive page
    cache) at the limit in the probe taken right after the failure (``resource_probe["agent_failure"]``; only a sandbox still
    answering has one), or out-of-memory output in the last two observations.
    Bare ``Killed`` / exit 137 are left out: a timeout kill prints the same."""
    late = resource_probe.get("agent_failure") or {}
    boot = resource_probe.get("boot") or {}
    oom_kills = late.get("cg_oom_kill", 0) - boot.get("cg_oom_kill", 0)
    if oom_kills > 0:
        return f"cg_oom_kill +{oom_kills}"
    # Working set: usage minus inactive page cache, which the kernel reclaims
    # before it OOMs (a build or a big read sits at the limit on cache alone).
    for used_key, inactive_key, limit_key in (
        ("cg_memory.current", "cg_inactive_file", "cg_memory.max"),
        (
            "cg_memory.usage_in_bytes",
            "cg_total_inactive_file",
            "cg_memory.limit_in_bytes",
        ),
    ):
        used, inactive = late.get(used_key), late.get(inactive_key)
        limit = late.get(limit_key)
        if used is None or inactive is None or not limit:
            continue
        working = used - inactive
        if working >= _MEMORY_NEAR_LIMIT * limit:
            return (
                f"working_set={working} ({used_key} - {inactive_key}) "
                f">= {_MEMORY_NEAR_LIMIT:.0%} of {limit}"
            )
    for turn in captured[-2:]:
        messages = turn.messages[-1:] if turn.messages_are_full_prompt else turn.messages
        hit = _MEMORY_MARKS.search(_message_text(list(messages)))
        if hit is not None:
            return f"observation: {hit.group(0)}"
    return None


# What a death right after these commands may be masked for: they neither run
# the agent's own code or a build nor wait on something already running. Most
# Daytona deaths (sandbox_gone) come right after a build, a solver script, a
# fork-heavy test or an endless recursion: the agent's resource use,
# which a dead sandbox's cgroup can no longer show. Anything else in the last
# two turns, an empty wait or C-c included, keeps the death scored 0.
_LIGHT_PROGRAMS = frozenset(
    "cat ls echo printf sed grep egrep fgrep head tail wc cd pwd mkdir cp mv rm "
    "chmod chown touch ln git supervisorctl kill curl diff sort uniq awk cut tr "
    "tee true sleep which env export stat file readlink df ps id whoami date "
    "test [ socat nl od xxd less more".split()
)
_ENV_ASSIGN = re.compile(r"^\w+=")
_CONTROL_KEYS = frozenset({"C-c", "C-d", "C-z", "C-\\"})
_SHELL_PUNCTUATION = frozenset({";", "&", "&&", "|", "||", "\n", ";;", "(", ")"})


def _simple_commands(body: str) -> list[list[str]] | None:
    """``body`` split into simple commands (quote-aware), or None when it does
    not parse as shell (an unbalanced quote)."""
    lexer = shlex.shlex(body, posix=True, punctuation_chars=";&|()\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    lexer.commenters = "#"
    try:
        tokens = list(lexer)
    except ValueError:
        return None
    commands: list[list[str]] = [[]]
    for token in tokens:
        if token in _SHELL_PUNCTUATION or set(token) <= set(";&|()\n"):
            commands.append([])
        else:
            commands[-1].append(token)
    return [c for c in commands if c]


def _heavy_last_command(captured: list[CapturedTurn]) -> str | None:
    """The first command of the last two turns that is not light (see
    _LIGHT_PROGRAMS), or a marker for turns that sent nothing to run."""
    commands = last_turn_commands(captured)
    if not commands:
        return "<no command>"
    for command in commands:
        body = _HEREDOC_BODY.sub("\n", command)
        if not body.strip() or body.strip() in _CONTROL_KEYS:
            return command.strip()[:120] or "<empty keystrokes>"
        simple = _simple_commands(body)
        if simple is None:
            return body.strip()[:120]
        for tokens in simple:
            while tokens and (
                _ENV_ASSIGN.match(tokens[0]) or tokens[0] in ("sudo", "nohup", "{")
            ):
                tokens = tokens[1:]
            if tokens and tokens[0] == "timeout":
                tokens = tokens[2:]
            if not tokens or tokens[0].startswith((">", "<", "}")):
                continue
            program = tokens[0].rsplit("/", 1)[-1]
            if program not in _LIGHT_PROGRAMS:
                return " ".join(tokens)[:120]
    return None


def _platform_mask_metrics(rollouts: list[Rollout]) -> list[m.Metric]:
    """Agent-stage failures kept masked as the platform's, by reason, and the
    sandbox deaths scored 0 on memory evidence instead (training only)."""
    failures: list[dict] = [
        f if isinstance(f := rollout.diagnostics.get("failure"), dict) else {}
        for rollout in rollouts
    ]
    masked = [f.get("platform_mask") for f in failures]
    return [
        m.Metric("rollout/platform_mask_count", m.Sum(sum(r is not None for r in masked))),
        *(
            m.Metric(f"rollout/platform_mask_{reason}_count", m.Sum(masked.count(reason)))
            for reason in _PLATFORM_MASK_REASONS
        ),
        m.Metric(
            "rollout/agent_memory_death_count",
            m.Sum(sum("memory_evidence" in f for f in failures)),
        ),
        m.Metric(
            "rollout/agent_heavy_command_death_count",
            m.Sum(sum("heavy_command" in f for f in failures)),
        ),
    ]
# A rewritten revision whose sandbox never builds (a Dockerfile `RUN curl` that
# GitHub refuses, a package that no longer exists) fails every group at setup
# and so never earns a signal; after this many consecutive such groups for one
# (task, rev) the trainer asks the loop to revert it. Two, so that one transient
# blip during a group does not revert a good rewrite.
_REVERT_AFTER_BUILD_FAILURES = 2
# Characters of a setup error kept in the rollout's failure diagnostics, and so
# in a revert signal: the tail, where Daytona puts the failed build step.
_BUILD_ERROR_TAIL = 2000
_SETUP_STAGES = frozenset({"setup", "build"})
_TIMEOUT_REASONS = frozenset({"sandbox_timeout", "wall_clock_timeout"})
# Agent-stage failures that keep the mask whatever the sandbox shows, as a
# timeout does: an installed agent whose status polls went unanswered for the
# whole give-up window (installed.AgentPollError). The harness's loss of contact says nothing about what the agent did, so no
# disk_exhausted, sandbox_destroyed or sandbox_failed rescoring applies.
_MASKED_AGENT_FAILURES = frozenset({"agent_poll_stalled"})
_DEBCONF_NONINTERACTIVE_CMD = (
    "command -v debconf-set-selections >/dev/null 2>&1 && "
    "echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections"
)


async def _set_debconf_noninteractive(sandbox: _RootSandbox) -> None:
    try:
        await sandbox.exec(
            _DEBCONF_NONINTERACTIVE_CMD, user="root", check=False, timeout=60
        )
    except Exception as e:  # noqa: BLE001 -- a convenience, never fail a rollout on it
        logger.warning(f"[tmax] debconf noninteractive setup failed: {e}")


def _captured_to_turns(
    captured: list[CapturedTurn], group_id: str, rollout_idx: int
) -> list[RolloutTurn]:
    """Lay the adapter's captured turns out as RolloutTurns.

    Two jobs. Empty-completion turns are dropped so rollout_to_training_samples
    only sees trainable turns (a non-final empty completion would otherwise
    raise).

    And the conversation is laid back out. Without it a rollout dump holds token
    ids and a reward, so answering "what did the agent actually type" means
    re-running the episode; these fields are logging-only and never reach the
    loss. The adapter captures the conversation as a delta per turn -- storing
    the full history on every turn is quadratic in episode length -- so it is
    reassembled here into the shape RolloutTurn documents: ``prompt_messages``
    is the conversation up to a turn, ``env_messages`` is what the environment
    replied afterwards.
    """
    turns: list[RolloutTurn] = []
    pending_env: list[Message] = []
    for ct in captured:
        if not ct.completion_token_ids:
            # An over-budget turn is dropped, but the environment output that
            # pushed it over budget is the episode's last observation. Hold it
            # for the previous turn rather than losing it.
            if not ct.messages_are_full_prompt:
                pending_env.extend(ct.messages)
            continue
        if ct.messages_are_full_prompt:
            # First turn, or a prompt re-rendered from scratch: these messages
            # ARE the conversation up to here, so nothing stays pending for the
            # turn before it.
            prompt_messages = list(ct.messages)
            pending_env = []
        else:
            prompt_messages = []
            pending_env.extend(ct.messages)
        if turns and pending_env:
            turns[-1].env_messages = pending_env
        turns.append(
            RolloutTurn(
                rollout_id=RolloutTurnID(
                    group_id=group_id, rollout_id=rollout_idx, turn_id=len(turns)
                ),
                prompt_token_ids=ct.prompt_token_ids,
                completion_token_ids=ct.completion_token_ids,
                completion_logprobs=ct.completion_logprobs,
                completion_topk=ct.completion_topk,
                min_policy_version=ct.min_policy_version,
                max_policy_version=ct.max_policy_version,
                prompt_messages=prompt_messages,
                completion_message=ct.completion_message,
                metrics=ct.metrics,
            )
        )
        pending_env = []
    if turns and pending_env:
        turns[-1].env_messages = pending_env
    return turns


# Stand-in for "no turn cap" (Terminus-2 needs an int); the time budget ends the run.
_UNCAPPED_TURNS = 1_000_000


@dataclass(slots=True)
class _SandboxRolloutDiagnostics:
    sandbox_id: str
    disk_gb: int | None
    issue_counts: dict[str, int]
    issues: tuple[SandboxIssue, ...]
    num_dropped_details: int
    infra_failed: bool = False
    failure: dict = field(default_factory=dict)
    terminal_events: list[dict] = field(default_factory=list)
    # Seconds per phase, filled as the rollout passes through them; empty for a
    # rollout that died before reaching one. _timing_metrics reads it.
    timing: dict = field(default_factory=dict)
    # What the sandbox could reach at boot (_net_probe): one entry per target,
    # so a run on a cluster with a different egress policy leaves a record of
    # what tasks that use the network were facing.
    net_probe: dict = field(default_factory=dict)
    # Disk and memory the sandbox used (_resource_probe), at boot and after
    # grading; what per-task resource rows are sized from.
    resource_probe: dict = field(default_factory=dict)


# Network probe run inside every sandbox right after boot, before the agent's
# clock starts. Tasks are allowed to use the network, and a cluster's egress
# policy is the first thing to differ when the harness moves (a managed cluster
# will not look like Daytona), so every rollout records what it could reach:
# DNS, HTTPS and ICMP to a few public hosts, with timings. Bounded by
# TT_SANDBOX_NET_PROBE_SEC in total; TT_SANDBOX_NET_PROBE=0 switches it off.
_NET_PROBE_TARGETS = os.environ.get(
    "TT_SANDBOX_NET_PROBE_TARGETS", "pypi.org,github.com,huggingface.co"
).split(",")
_NET_PROBE_SEC = int(os.environ.get("TT_SANDBOX_NET_PROBE_SEC", "20"))
_NET_PROBE_SCRIPT = r"""
ms() { date +%s%N 2>/dev/null | cut -c1-13 || date +%s000; }
for h in __TARGETS__; do
  t0=$(ms)
  if command -v getent >/dev/null 2>&1; then getent hosts "$h" >/dev/null 2>&1 && d=ok || d=fail
  elif command -v python3 >/dev/null 2>&1; then python3 -c "import socket,sys; socket.gethostbyname(sys.argv[1])" "$h" >/dev/null 2>&1 && d=ok || d=fail
  else d=notool; fi
  t1=$(ms)
  if command -v curl >/dev/null 2>&1; then c=$(curl -sS -o /dev/null -m 5 -w '%{http_code}' "https://$h/" 2>/dev/null); [ -n "$c" ] || c=err
  elif command -v wget >/dev/null 2>&1; then wget -q --spider -T 5 "https://$h/" >/dev/null 2>&1 && c=ok || c=err
  elif command -v python3 >/dev/null 2>&1; then c=$(python3 -c "import urllib.request,sys
try:
    print(urllib.request.urlopen('https://'+sys.argv[1]+'/', timeout=5).status)
except Exception as e:
    print('err:'+type(e).__name__)" "$h" 2>/dev/null); [ -n "$c" ] || c=err
  else c=notool; fi
  t2=$(ms)
  echo "$h dns=$d dns_ms=$((t1-t0)) http=$c http_ms=$((t2-t1))"
done
if command -v ping >/dev/null 2>&1; then ping -c1 -W2 1.1.1.1 >/dev/null 2>&1 && echo "icmp=ok" || echo "icmp=fail"; else echo "icmp=notool"; fi
"""


async def _net_probe(sandbox) -> dict:
    """Run the boot-time network probe and parse it into a dict. Never raises:
    a probe that cannot run is itself the finding."""
    if os.environ.get("TT_SANDBOX_NET_PROBE", "1") == "0":
        return {}
    script = _NET_PROBE_SCRIPT.replace("__TARGETS__", " ".join(_NET_PROBE_TARGETS))
    t0 = time.monotonic()
    out: dict = {"secs": 0.0, "targets": {}}
    try:
        code, stdout, stderr = await sandbox.exec(script, user="root", timeout=_NET_PROBE_SEC)
    except Exception as e:  # noqa: BLE001 -- the record carries the failure
        out["error"] = f"{type(e).__name__}: {e}"[:200]
        out["secs"] = round(time.monotonic() - t0, 1)
        return out
    out["secs"] = round(time.monotonic() - t0, 1)
    out["exit"] = code
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("icmp="):
            out["icmp"] = line.split("=", 1)[1]
            continue
        host, *fields = line.split()
        out["targets"][host] = dict(f.split("=", 1) for f in fields if "=" in f)
    if stderr:
        out["stderr"] = stderr[-200:]
    return out


# Disk/memory probe run at boot and again after grading, so a task's resource
# row can be sized from what rollouts actually used (agent + verifier), not
# from a reference solution's replay. Disk is the root filesystem's used bytes
# at that moment (files are rarely deleted, so the post-grade reading is close
# to the peak; on Daytona the image layers are not counted, as the quota
# isn't); memory is the cgroup's lifetime peak (page cache included) plus its
# OOM-kill count. Recorded only; never affects reward. TT_SANDBOX_RESOURCE_PROBE=0 turns it off.
_RESOURCE_PROBE_SEC = int(os.environ.get("TT_SANDBOX_RESOURCE_PROBE_SEC", "15"))
_RESOURCE_PROBE_SCRIPT = r"""
df -B1 -P / 2>/dev/null | awk 'NR==2 {print "disk_used=" $3; print "disk_total=" $2}'
for f in memory.peak memory.max memory.current memory/memory.max_usage_in_bytes memory/memory.limit_in_bytes memory/memory.usage_in_bytes; do
  [ -r "/sys/fs/cgroup/$f" ] && echo "cg_$(basename $f)=$(cat /sys/fs/cgroup/$f)"
done
awk '$1 == "oom_kill" {print "cg_oom_kill=" $2}' /sys/fs/cgroup/memory.events 2>/dev/null
awk '$1 == "inactive_file" {print "cg_inactive_file=" $2}' /sys/fs/cgroup/memory.stat 2>/dev/null
awk '$1 == "total_inactive_file" {print "cg_total_inactive_file=" $2}' /sys/fs/cgroup/memory/memory.stat 2>/dev/null
exit 0
"""


async def _resource_probe(sandbox) -> dict:
    """Read the sandbox's disk and memory use into a dict of byte counts.
    Never raises: a failed probe records its error instead."""
    if os.environ.get("TT_SANDBOX_RESOURCE_PROBE", "1") == "0":
        return {}
    out: dict = {}
    try:
        _, stdout, _ = await sandbox.exec(
            _RESOURCE_PROBE_SCRIPT, user="root", timeout=_RESOURCE_PROBE_SEC
        )
    except Exception as e:  # noqa: BLE001 -- the record carries the failure
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    for line in (stdout or "").splitlines():
        key, sep, val = line.strip().partition("=")
        if sep and val.isdigit():
            out[key] = int(val)
    return out


def _sandbox_issue_metrics(
    issue_counts_by_rollout: list[Mapping[str, int]],
) -> list[m.Metric]:
    """Summarize bounded sandbox issue categories for one sibling group."""
    assert issue_counts_by_rollout, "a TMax rollout group must contain siblings"
    num_rollouts = len(issue_counts_by_rollout)

    def _num_events(counts: Mapping[str, int], kinds: set[str] | None = None) -> int:
        if kinds is None:
            return sum(counts.values())
        return sum(counts.get(kind, 0) for kind in kinds)

    def _frac(kinds: set[str] | None = None) -> float:
        return (
            sum(
                1.0
                for counts in issue_counts_by_rollout
                if _num_events(counts, kinds) > 0
            )
            / num_rollouts
        )

    def _events_mean(kinds: set[str] | None = None) -> float:
        return (
            sum(_num_events(counts, kinds) for counts in issue_counts_by_rollout)
            / num_rollouts
        )

    return [
        m.Metric("rollout/sandbox_issue_frac", m.Mean(_frac())),
        m.Metric("rollout/sandbox_issue_events_mean", m.Mean(_events_mean())),
        m.Metric("rollout/sandbox_disk_full_frac", m.Mean(_frac(_DISK_ISSUE_KINDS))),
        m.Metric(
            "rollout/sandbox_disk_full_events_mean",
            m.Mean(_events_mean(_DISK_ISSUE_KINDS)),
        ),
        m.Metric(
            "rollout/sandbox_transport_issue_frac",
            m.Mean(_frac(_TRANSPORT_ISSUE_KINDS)),
        ),
        m.Metric(
            "rollout/sandbox_transport_issue_events_mean",
            m.Mean(_events_mean(_TRANSPORT_ISSUE_KINDS)),
        ),
        m.Metric(
            "rollout/sandbox_provision_issue_frac",
            m.Mean(_frac(_PROVISION_ISSUE_KINDS)),
        ),
        m.Metric("rollout/sandbox_timeout_frac", m.Mean(_frac(_TIMEOUT_ISSUE_KINDS))),
    ]


def _drop_context_wall_turn(
    turns: list[RolloutTurn], captured: list[CapturedTurn]
) -> None:
    """Drop the last trainable turn when the context wall cut it off.

    A graded context-limit rollout can now score 1, and its final completion
    stopped mid-generation at the wall; training on it would reinforce a
    fragment. The episode keeps at least one turn."""
    last = next((ct for ct in reversed(captured) if ct.completion_token_ids), None)
    if len(turns) > 1 and last is not None and last.finish_reason == "length":
        turns.pop()


def _strict_reward_metric(rollouts: list[Rollout]) -> m.Metric:
    """The submit-only score (unsubmitted and infra-failed rollouts count 0): the
    validation reward before ``eval_grade_unsubmitted``."""
    return m.Metric(
        "rollout/strict_reward_mean",
        m.Mean.from_list(
            [
                (d.get("sparse_reward") or 0.0)
                if d["submitted"] and not d["infra_failed"]
                else 0.0
                for d in (rollout.diagnostics for rollout in rollouts)
            ]
        ),
    )


def _shadow_grade_metrics(rollouts: list[Rollout]) -> list[m.Metric]:
    """The group's solve rate if unsubmitted rollouts were graded too.

    ``shadow_unsubmitted_pass_frac``: of the unsubmitted rollouts whose shadow
    verifier ran, the fraction that passed -- the zeros that were real solves.
    ``shadow_reward_mean``: every non-infra rollout at its verdict under the
    grade-everything rule (submitted -> its binary reward, unsubmitted -> its
    shadow verdict, or 0 where none ran, e.g. a skipped validation timeout).
    Infra failures carry no verdict and are left out of both.
    """
    shadow, graded = [], []
    for rollout in rollouts:
        d = rollout.diagnostics
        if d["infra_failed"]:
            continue
        if d["submitted"]:
            graded.append(d["sparse_reward"])
        elif d["shadow_reward"] is not None:
            shadow.append(1.0 if d["shadow_reward"] > 0 else 0.0)
            graded.append(d["shadow_reward"])
        else:
            graded.append(0.0)
    return [
        m.Metric("rollout/shadow_unsubmitted_pass_frac", m.Mean.from_list(shadow)),
        m.Metric("rollout/shadow_reward_mean", m.Mean.from_list(graded)),
    ]


def _verifier_network_metrics(rollouts: list[Rollout]) -> list[m.Metric]:
    """How often the verifier hit the network before its tests ran.

    ``unscored``: rollouts left without a verdict for it (grading's
    VerifierNetworkError). ``rescued``: the retry produced a verdict.
    ``scored``: the failure was scored as is because the agent had changed
    the sandbox's network config."""
    outcomes = [
        ((rollout.diagnostics.get("verifier") or {}).get("network") or {}).get("outcome")
        for rollout in rollouts
    ]
    unscored = [
        (rollout.diagnostics.get("failure") or {}).get("reason") == "verifier_network"
        for rollout in rollouts
    ]
    return [
        m.Metric("rollout/verifier_network_unscored_frac", m.Mean.from_list(unscored)),
        m.Metric("rollout/verifier_network_unscored_count", m.Sum(sum(unscored))),
        m.Metric(
            "rollout/verifier_network_rescued_count",
            m.Sum(sum(o == "rescued" for o in outcomes)),
        ),
        m.Metric(
            "rollout/verifier_network_scored_count",
            m.Sum(sum(o == "scored" for o in outcomes)),
        ),
    ]


def _verifier_disk_metrics(rollouts: list[Rollout]) -> list[m.Metric]:
    """What the verifier disk rules did (grading's TMAX_VERIFIER_DISK_*).

    ``unscored``: grading ran out of disk on a sandbox that had the threshold
    free before it. ``agent``: it ran out with less free, the agent's 0.
    ``gate_skipped``: prestage or warm-up steps the free-space gate left to
    test.sh (``all`` counts once)."""
    disks = [
        (rollout.diagnostics.get("verifier") or {}).get("disk") or {} for rollout in rollouts
    ]
    unscored = [
        (rollout.diagnostics.get("failure") or {}).get("reason") == "verifier_disk"
        for rollout in rollouts
    ]
    return [
        m.Metric("rollout/verifier_disk_unscored_frac", m.Mean.from_list(unscored)),
        m.Metric("rollout/verifier_disk_unscored_count", m.Sum(sum(unscored))),
        m.Metric(
            "rollout/verifier_disk_agent_count",
            m.Sum(sum(d.get("blame") == "agent" for d in disks)),
        ),
        m.Metric(
            "rollout/verifier_disk_gate_skipped_count",
            m.Sum(sum(len(d.get("skipped") or []) for d in disks)),
        ),
    ]


def _rule_termination_metrics(rollouts: list[Rollout]) -> list[m.Metric]:
    """How often the strict rules ended a group's episodes, and on which turn.

    ``*_terminated_frac`` and ``rule_terminated_opening_frac`` are over every
    sibling; the turn mean is over the terminated ones only and is left out when
    there are none.
    """
    n = len(rollouts)
    reasons = [r.diagnostics.get("finish_reason") for r in rollouts]
    turns = [
        r.diagnostics.get("violation_turn", 0)
        for r, reason in zip(rollouts, reasons, strict=True)
        if reason in _RULE_TERMINATED_REASONS
    ]
    out = [
        m.Metric(
            "rollout/format_terminated_frac",
            m.Mean(sum(reason == "format_error" for reason in reasons) / n),
        ),
        m.Metric(
            "rollout/truncation_terminated_frac",
            m.Mean(sum(reason == "truncated" for reason in reasons) / n),
        ),
        m.Metric(
            "rollout/rule_terminated_opening_frac",
            m.Mean(sum(turn == 1 for turn in turns) / n),
        ),
    ]
    if turns:
        out.append(
            m.Metric("rollout/rule_terminated_turn_mean", m.Mean.from_list(turns))
        )
    return out


def _message_text(value) -> str:
    """Every string in a completion message (content blocks, thinking, text),
    skipping the ``role`` / ``type`` tags."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return "\n".join(
            _message_text(v) for k, v in value.items() if k not in ("role", "type")
        )
    if isinstance(value, (list, tuple)):
        return "\n".join(_message_text(v) for v in value)
    return ""


def _script_mix_metrics(rollouts: list[Rollout]) -> list[m.Metric]:
    """Non-Latin script in the policy's completions, per sibling then averaged.

    ``nonlatin_per_1k_chars_mean`` is the character density; the two turn
    fractions count turns with any non-Latin character and with a Latin letter
    touching a CJK character. Siblings without completed turns are skipped.
    """
    density, nonlatin_turns, adjacent_turns = [], [], []
    for rollout in rollouts:
        messages = [getattr(turn, "completion_message", None) for turn in rollout.turns]
        texts = [_message_text(message) for message in messages if message]
        if not texts:
            continue
        chars = sum(len(t) for t in texts)
        density.append(
            1000.0 * sum(len(_NON_LATIN_RE.findall(t)) for t in texts) / max(chars, 1)
        )
        nonlatin_turns.append(
            sum(bool(_NON_LATIN_RE.search(t)) for t in texts) / len(texts)
        )
        adjacent_turns.append(
            sum(bool(_LATIN_CJK_ADJACENT_RE.search(t)) for t in texts) / len(texts)
        )
    if not density:
        return []
    return [
        m.Metric("rollout/nonlatin_per_1k_chars_mean", m.Mean.from_list(density)),
        m.Metric("rollout/nonlatin_turn_frac", m.Mean.from_list(nonlatin_turns)),
        m.Metric(
            "rollout/latin_cjk_adjacent_turn_frac", m.Mean.from_list(adjacent_turns)
        ),
    ]


def _timing_metrics(timings: list[Mapping[str, float]]) -> list[m.Metric]:
    """Where the group's rollouts spent their wall clock, by phase.

    The phases have different owners, and a rollout that runs out of budget
    looks identical whichever one consumed it. ``finish_reason`` says the
    budget ran out; only this says whether the agent spent it running commands
    or waiting for the generator. The 2026-09-16 offline136 eval is the case
    that motivated it: 21% of attempts over the budget with 1% of the agent
    loop spent on commands, against 0.3% and 26% for a run of the same data
    with five generators instead of one. Nothing on the dashboard separated
    them.

    Rollouts that died before a phase carry no key for it and are left out of
    that phase's mean rather than counted as zero.
    """
    out: list[m.Metric] = []

    def mean_of(key: str, name: str) -> None:
        vals = [t[key] for t in timings if t.get(key) is not None]
        if vals:
            out.append(m.Metric(name, m.Mean(sum(vals) / len(vals))))

    mean_of("boot_secs", "rollout/boot_secs_mean")
    mean_of("agent_secs", "rollout/agent_secs_mean")
    mean_of("agent_exec_secs", "rollout/agent_exec_secs_mean")
    mean_of("grade_secs", "rollout/grade_secs_mean")
    mean_of("shadow_grade_secs", "rollout/shadow_grade_secs_mean")

    # The agent loop split. A loop of zero seconds has no split to report.
    loops = [
        (t["agent_secs"], t["agent_exec_secs"])
        for t in timings
        if t.get("agent_secs") and t.get("agent_exec_secs") is not None
    ]
    if loops:
        waits = [loop - ex for loop, ex in loops]
        out.append(
            m.Metric("rollout/gen_wait_secs_mean", m.Mean(sum(waits) / len(waits)))
        )
        out.append(
            m.Metric(
                "rollout/agent_exec_frac",
                m.Mean(sum(ex / loop for loop, ex in loops) / len(loops)),
            )
        )
        out.append(
            m.Metric(
                "rollout/gen_wait_frac",
                m.Mean(
                    sum(w / loop for w, (loop, _) in zip(waits, loops)) / len(loops)
                ),
            )
        )
    return out


def _format_breakdown_metrics(
    breakdowns: list[Mapping[str, int] | None],
) -> list[m.Metric]:
    """Split the group's format errors by category, plus streak / repeat /
    truncation counters. Only siblings whose harness reported a breakdown
    (Terminus) count; with none, nothing is emitted."""
    present = [b for b in breakdowns if b]
    if not present:
        return []
    n = len(present)

    def mean(values) -> m.Mean:
        return m.Mean(sum(values) / n)

    out = []
    for category in FORMAT_ERROR_CATEGORIES:
        counts = [b.get(category, 0) for b in present]
        out += [
            m.Metric(f"rollout/format_error_{category}_mean", mean(counts)),
            m.Metric(
                f"rollout/format_error_{category}_frac",
                mean(1.0 if c > 0 else 0.0 for c in counts),
            ),
        ]
    max_streaks = [b.get("max_streak", 0) for b in present]
    out += [
        m.Metric(
            "rollout/format_error_opening_streak_mean",
            mean(b.get("opening_streak", 0) for b in present),
        ),
        m.Metric("rollout/format_error_max_streak_mean", mean(max_streaks)),
        m.Metric("rollout/format_error_max_streak_max", m.Max(float(max(max_streaks)))),
        m.Metric(
            "rollout/repeat_turn_frac_mean",
            mean(
                b.get("repeat_turns", 0) / b["replies"] if b.get("replies") else 0.0
                for b in present
            ),
        ),
        m.Metric(
            "rollout/truncated_turns_mean",
            mean(b.get("truncated_turns", 0) for b in present),
        ),
        m.Metric(
            "rollout/confirm_asks_mean",
            mean(b.get("confirm_asks", 0) for b in present),
        ),
        # miniswe under TMAX_MINISWE_LENIENT_PARSE: replies run that upstream rejects.
        m.Metric(
            "rollout/lenient_parses_mean",
            mean(b.get("lenient_parses", 0) for b in present),
        ),
    ]
    # Of the siblings Terminus-2 asked "Are you sure?", the share that declined
    # at least once (went back to work instead of confirming).
    asked = [b for b in present if b.get("confirm_asks", 0) > 0]
    if asked:
        out.append(
            m.Metric(
                "rollout/confirm_declined_frac",
                m.Mean(sum(b.get("confirm_declines", 0) > 0 for b in asked) / len(asked)),
            )
        )
    return out


def _finish_reason_metrics(finish_reasons: list[str]) -> list[m.Metric]:
    """Return exhaustive per-reason fractions for one completed rollout group."""
    assert finish_reasons, "a TMax rollout group must contain at least one sibling"
    unexpected = set(finish_reasons).difference(_FINISH_REASONS)
    assert not unexpected, f"unexpected TMax finish reasons: {sorted(unexpected)}"

    num_rollouts = len(finish_reasons)
    return [
        m.Metric(
            f"rollout/finish_{reason}_frac",
            m.Mean(
                sum(1.0 for finish_reason in finish_reasons if finish_reason == reason)
                / num_rollouts
            ),
        )
        for reason in _FINISH_REASONS
    ]


def _ctrf_metrics(reports: list[dict | None]) -> list[m.Metric]:
    """Summarize the verifier's per-test CTRF reports for one sibling group.

    The reward is binary (all tests pass), so these say WHY a zero happened: the
    test-level pass fraction plus which canonical check failed. Fractions are over
    the siblings that produced a report; with none, the empty means are NaN and the
    metrics aggregator drops them.
    """
    assert reports, "a TMax rollout group must contain at least one sibling"
    present = [report for report in reports if report]
    metrics = [
        m.Metric("rollout/ctrf_report_frac", m.Mean(len(present) / len(reports))),
        m.Metric(
            "rollout/ctrf_test_pass_frac",
            m.Mean.from_list(
                [
                    fraction
                    for fraction in (ctrf_pass_fraction(report) for report in present)
                    if fraction is not None
                ]
            ),
        ),
    ]
    metrics += [
        m.Metric(
            f"rollout/ctrf_check_{key}_fail_frac",
            m.Mean.from_list(
                [
                    float(any(key in name for name in report["failed"]))
                    for report in present
                ]
            ),
        )
        for key in _CTRF_CHECK_KEYS
    ]
    return metrics


class _RootSandbox:
    """Sandbox wrapper that forces every operation to run as ``root``.

    tmax tasks need root to touch system paths (``/logs``, ``/output``, ``/app``).
    This delegates to the underlying sandbox with the requested ``user`` overridden
    to ``root``, so the agent harness (and ``grade_tmax``) run entirely as root.
    """

    def __init__(self, inner: Sandbox, timing: dict | None = None) -> None:
        self._inner = inner
        # In-sandbox command wall-clock, accumulated across every exec so a
        # rollout can report how much of its time was spent running commands in
        # the sandbox (apt/pip/pytest/tmux round trips) vs generating tokens or
        # waiting on the shared generator. The caller passes a dict it hoisted
        # above the sandbox's scope; None self-owns one for standalone use.
        self._timing = timing if timing is not None else {"exec_secs": 0.0, "exec_n": 0}

    @property
    def sandbox_id(self) -> str:
        return self._inner.sandbox_id

    @property
    def allocated_disk_gb(self) -> int | None:
        return self._inner.allocated_disk_gb

    @property
    def issue_tracker(self) -> SandboxIssueTracker:
        return self._inner.issue_tracker

    async def exec(self, cmd: str, *, user: str = "root", **kwargs):
        _t0 = time.monotonic()
        try:
            return await self._inner.exec(cmd, user="root", **kwargs)
        finally:
            self._timing["exec_secs"] = (
                self._timing.get("exec_secs", 0.0) + time.monotonic() - _t0
            )
            self._timing["exec_n"] = self._timing.get("exec_n", 0) + 1

    async def write_file(self, sandbox_path: str, content, *, user: str = "root"):
        return await self._inner.write_file(sandbox_path, content, user="root")

    async def read_file(self, sandbox_path: str, *, user: str = "root") -> str:
        return await self._inner.read_file(sandbox_path, user="root")


# Floor applied ONLY to a task's own declared agent budget (Harbor
# ``[agent].timeout_sec``). Today that means the TB2.1 eval set --
# ``prepare_tb2_1_data`` extracts the declaration; RTS/TerminalWorld training rows carry
# none and keep the configured ``time_budget_sec``, so training throughput stays under
# launcher control while eval gets the wall clock its tasks actually need.
#
# A declared budget is raised to the floor, never lowered: many tasks declare 900s,
# far short of what a 120-turn Terminus-2 episode needs in a 2 vCPU sandbox, where
# most of the wall clock is in-sandbox command execution (apt, pip, pytest, tmux
# round trips), not token generation. 5400 (1.5 h) fits a full episode at ~16-20 s
# per turn without letting unsolvable tasks run for hours.
_DECLARED_AGENT_BUDGET_FLOOR_SEC = int(
    os.environ.get("SWE_AGENT_TIMEOUT_FLOOR_SEC", "5400")
)

# Seconds to let an ENTRYPOINT reach a state the agent can use. It is a startup
# script, not a health-checked service: the ones in these corpora bind a local port
# or append to /etc/hosts and are ready well inside this, and there is no generic
# readiness signal to wait on instead.
_ENTRYPOINT_SETTLE_SEC = 2.0
_ENTRYPOINT_LOG = "/tmp/.titan_entrypoint.log"


# SWE_SYNC_WAIT_FOR_REWRITES=1: the next training group is drawn only after
# every evolution signal this run wrote has a ledger line, i.e. the evolve loop
# has finished (and published) or declined every rewrite this run asked for.
# Earlier runs in the same root never hold it back. With
# one active group (slots release after the weight pull) this makes a step
# rollout -> train -> sync -> rewrites done -> next rollout.
_SYNC_WAIT_FOR_REWRITES = os.environ.get("SWE_SYNC_WAIT_FOR_REWRITES", "0") == "1"
# Write each rollout record from a worker thread instead of the event loop (see
# _write_rollout_record). Same file, same bytes. On by default (it cuts event-loop
# lag and attempt wall time); =0 writes on the loop.
_RECORD_WRITE_OFF_LOOP = os.environ.get("SWE_ROLLOUT_RECORD_WRITE_THREAD", "1") == "1"
# While a finished rollout waits for the rest of its group, keep its turns' token
# ids as tuples: the collector skips tuples of ints, and these O(turns^2) lists
# were the largest thing left for each full GC pass to walk (see
# SWE_ADAPTER_COMPACT_TURNS for the in-flight half). The group gets lists back
# before anything reads them. On by default; =0 keeps lists.
_COMPACT_FINISHED = os.environ.get("SWE_COMPACT_FINISHED_ROLLOUTS", "1") == "1"

_TURN_ID_FIELDS = ("prompt_token_ids", "completion_token_ids", "completion_logprobs")


def _compact_turns(rollout: Rollout) -> None:
    for turn in rollout.turns:
        for name in _TURN_ID_FIELDS:
            value = getattr(turn, name)
            if isinstance(value, list):
                setattr(turn, name, tuple(value))


def _expand_turns(rollout: Rollout) -> None:
    for turn in rollout.turns:
        for name in _TURN_ID_FIELDS:
            value = getattr(turn, name)
            if isinstance(value, tuple):
                setattr(turn, name, list(value))


async def _compact_when_done(coro):
    result = await coro
    if _COMPACT_FINISHED:
        _compact_turns(result[0])
    return result
_SYNC_REWRITE_TIMEOUT_SEC = float(
    os.environ.get("SWE_SYNC_REWRITE_TIMEOUT_SEC", "14400")
)


def _pending_signals(root: layout.Root, run_name: str) -> list[str]:
    """Signal ids of run ``run_name`` (every scheduled attempt of it: the launcher
    suffixes each attempt's directory with ``--attempt-...``) that the evolve
    loop has not written a ledger line for yet."""
    base = run_name.split("--attempt-")[0]
    signals = {
        f"{run.name}/{path.stem}"
        for run in root.run_dirs()
        if run.name.split("--attempt-")[0] == base and run.signals.is_dir()
        for path in run.signals.glob("*.json")
    }
    if not signals:
        return []
    ledger = root.evolution.ledger
    seen = set()
    if ledger.is_file():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                seen.add(json.loads(line).get("signal"))
            except ValueError:
                continue
    return sorted(signals - seen)


def _wait_for_rewrites() -> bool:
    """Block until no signal is pending; True when it waited at all."""
    root = layout.Root.from_env()
    run = layout.Run.from_env()
    if root is None or run is None:
        return False
    start = time.monotonic()
    last_log = 0.0
    blocked = False
    while pending := _pending_signals(root, run.name):
        waited = time.monotonic() - start
        if waited > _SYNC_REWRITE_TIMEOUT_SEC:
            logger.warning(
                f"[tmax] sync: {len(pending)} rewrite(s) still pending after "
                f"{waited:.0f}s (SWE_SYNC_REWRITE_TIMEOUT_SEC); drawing anyway: "
                f"{pending[:3]}"
            )
            return True
        if waited - last_log >= 300 or last_log == 0.0:
            last_log = waited or 1e-9
            logger.info(
                f"[tmax] sync: next group waits for {len(pending)} rewrite(s) "
                f"({waited:.0f}s so far): {pending[:3]}"
            )
        time.sleep(15)
        blocked = True
    if blocked:
        logger.info(
            f"[tmax] sync: rewrites done after {time.monotonic() - start:.0f}s"
        )
    return blocked


_RUN_DIR_UNSET_LOGGED = False


def _run_dir() -> layout.Run | None:
    """The run directory this process writes under, or None when the launcher
    exported no ``TRL_RUN_DIR`` (a smoke test, a bare ``python -m``). None means
    every writer in this module writes nothing. Said once, as a warning: with
    no signals the evolve loop has nothing to rewrite, so the run is fixed-task
    RL, and a run that silently produces no records is indistinguishable from
    one whose records were lost."""
    global _RUN_DIR_UNSET_LOGGED
    run = layout.Run.from_env()
    if run is None and not _RUN_DIR_UNSET_LOGGED:
        _RUN_DIR_UNSET_LOGGED = True
        logger.warning(
            "[tmax] TRL_RUN_DIR is unset: rollout records, evolution signals, "
            "advisories and pane dumps are off (no task evolution; launch "
            "through launch_9b.sh / launch_slurm.sh with TRL_BASE set)"
        )
    return run


def _note_image_without_tmux(
    sample: TMaxSample, *, group_id: int, rollout_idx: int
) -> None:
    """Record an image that reached a running sandbox without tmux in it: one
    line in the run's ``no_tmux`` advisory.

    The injected preinstall ends in `|| echo ... (non-fatal)`, so a build where it
    failed is indistinguishable from one where it worked, and the consequence shows
    up much later and somewhere else: Terminus self-installs at session bring-up,
    and on an image whose package lists were cleaned and which carries no compiler
    it cannot, so every rollout in the group ends having taken zero turns.

    Making the preinstall strict again is the real fix and is already a TODO in
    prepare_rts_data -- but strict turns these into build failures, which cost a
    Daytona create each and are retried, which is the problem that made it
    non-fatal in the first place. So neither blocks nor guesses here: one cheap
    exec turns "this image has no tmux" into a fact recorded against the task,
    available after one rollout instead of after a whole group has died.

    **This list is a warning, not a verdict, and must not be used to mask the
    pool.** Terminus usually installs tmux successfully at runtime; an image
    without it is only fatal when the runtime install ALSO fails, which needs
    both no package and no compiler. Measured on the first pass: 78 tasks landed
    here while none of them was among the groups that actually died at zero
    turns. Filtering on this one would drop 78 healthy tasks. It says where to
    look first when a group does die. One line per probe that failed, so the
    count of a task's lines is how often it has come up.
    """
    run = _run_dir()
    if run is None:
        return
    try:
        layout.append_jsonl(
            run.advisory("no_tmux"),
            {
                "stamp": layout.stamp(),
                "task": sample.instance_id,
                "image": sample.image,
                "reason": "no_tmux_in_image",
                "group": group_id,
                "rollout": rollout_idx,
            },
        )
    except OSError as e:
        logger.warning(f"[tmax] no-tmux advisory failed for {sample.instance_id}: {e}")


def _setup_build_error(rollout: Rollout) -> str | None:
    """The error of a rollout whose sandbox never came up, else None.

    Counts an infra failure at setup (Daytona BUILD_FAILED, a create that raised)
    and not a timeout, an agent- or verifier-stage loss, or a platform error
    (throttling, 5xx) that says nothing about the image. A build log can itself
    carry a 5xx (the failed `RUN curl`), so a BUILD_FAILED always counts.
    """
    d = rollout.diagnostics
    failure = d.get("failure") or {}
    if (
        not d.get("infra_failed")
        or failure.get("origin") == "agent"
        or failure.get("stage") not in _SETUP_STAGES
        or failure.get("reason") in _TIMEOUT_REASONS
    ):
        return None
    error = str(failure.get("error") or failure.get("reason") or "")
    if _PLATFORM_FAILURE.search(error) and "BUILD_FAILED" not in error:
        return None
    return error


def _write_rollout_record(
    run: layout.Run,
    *,
    sample: TMaxSample,
    group_id: int,
    rollout_idx: int,
    captured: list[CapturedTurn],
    renderer: Renderer,
    status: str,
    reward: float,
    submitted: bool,
    fmt_errors: int,
    error_msg: str,
    finish_reason: str,
    sandbox_diagnostics: _SandboxRolloutDiagnostics,
    exec_trace: list[dict],
    secs: float,
    budget_sec: int,
    agent: str = "",
    started: str,
    verifier: dict | None = None,
    ctrf: dict | None = None,
    format_breakdown: Mapping[str, int] | None = None,
    defer_write: bool = False,
    student_try: bool = False,
) -> str | None | tuple[str, Callable[[], None]]:
    """Write one completed rollout as ``<task>/g<group>-r<idx>.jsonl``
    and return that path relative to the run, or None when nothing was written.

    Line 1 is the outcome and its cost; every later line is one turn, decoded
    from the captured tokens (``rollout_record.turns_from_tokens``) rather than
    from parsed messages. The Terminus harness carries its command in XML and
    leaves the message content empty, so a message-based dump held nothing
    readable for 89,091 turns of one run; the token stream is also exactly what
    was trained on. Whole turns, uncut: a cap on the completion lands on the
    ``<commands>`` block at its end, which is the part a reader needs, and the
    stream is bounded upstream by the per-turn generation limit and Terminus's
    terminal window (at most 34k and 10k characters per turn over 300 dumps).

    ``reward`` is the verifier's verdict before the rubric's shaping; ``turns``
    counts the turn lines that follow, one per adapter round trip. Validation
    groups (negative ids) go under ``validation_rollouts/``; training groups
    go under ``rollouts/``; non_training student tries under ``student_tries/``.
    Saving each completed validation attempt preserves
    its evidence if the process exits before the controller writes its report.
    ``SWE_ROLLOUT_RECORDS=0`` switches the file off. Best-effort: a failed write
    is a warning, never a failed rollout.

    ``defer_write=True`` builds the record but leaves the file write to the
    caller: it returns ``(relative path, write)``, where ``write()`` writes the
    same bytes and returns None or a failure message (logged by the caller).
    """
    if os.environ.get("SWE_ROLLOUT_RECORDS", "1") != "1":
        return None
    path = run.rollout_record(
        sample.instance_id, group_id, rollout_idx, student_try=student_try
    )
    try:
        tokenizer = getattr(renderer, "tokenizer", None) or getattr(
            renderer, "_tokenizer", None
        )

        def decode(ids: list[int]) -> str:
            if tokenizer is None or not ids:
                return ""
            return tokenizer.decode(list(ids), skip_special_tokens=False)

        turns = rollout_record.turns_from_tokens(captured, decode)
        header = {
            "task": sample.instance_id,
            "rev": sample.rev,
            # Optional sample version id (the row's content sha); None when unset.
            "version": getattr(sample, "version", "") or None,
            "run": run.name,
            "group": group_id,
            "rollout": rollout_idx,
            "reward": float(reward),
            "status": status,
            "finish_reason": finish_reason,
            "submitted": bool(submitted),
            "format_errors": int(fmt_errors),
            "format_breakdown": dict(format_breakdown or {}),
            "infra_failed": sandbox_diagnostics.infra_failed,
            "failure": sandbox_diagnostics.failure,
            "terminal_events": sandbox_diagnostics.terminal_events,
            "error": error_msg,
            "sandbox": {
                "id": sandbox_diagnostics.sandbox_id,
                "disk_gb": sandbox_diagnostics.disk_gb,
                "issues": dict(sandbox_diagnostics.issue_counts),
                "dropped_details": sandbox_diagnostics.num_dropped_details,
            },
            # Seconds per phase (boot, agent loop, commands inside it, grading).
            # The exec trace below carries each command's own clock, so the gaps
            # between commands are the time waiting for the generator.
            "timing": dict(sandbox_diagnostics.timing),
            # What the sandbox could reach at boot: per target dns/http and
            # their milliseconds, plus icmp. Empty when the probe is off.
            "net_probe": dict(sandbox_diagnostics.net_probe),
            # Bytes of disk/memory in use at boot and after grading.
            "resource_probe": dict(sandbox_diagnostics.resource_probe),
            "secs": round(secs, 1),
            "budget_sec": int(budget_sec),
            "turns": len(turns),
            "started": started,
            "exec": list(exec_trace),
            "verifier": verifier,
            "ctrf": ctrf,
            # The harness that produced the turns (TMAX_AGENT).
            "agent": agent,
        }
        if defer_write:
            relative = path.relative_to(run.path).as_posix()

            def write() -> None:
                rollout_record.write_record(path, header, turns)

            return relative, write
        rollout_record.write_record(path, header, turns)
    except Exception as e:  # noqa: BLE001 -- a lost record must not fail a graded rollout
        logger.warning(f"[tmax] rollout record failed for {path}: {e}")
        return None
    return path.relative_to(run.path).as_posix()


def _write_pane(
    run: layout.Run, sample: TMaxSample, group_id: int, rollout_idx: int, text: str
) -> None:
    """File the Terminus terminal transcript beside the rollout record, as
    ``g<group>-r<idx>.pane`` in the same task directory (``TMAX_PANE_DUMP=1``).
    It is the screen as the model saw it, up to the 8 MiB the harness caps the
    pane at; the turn lines hold the same exchange as XML and reply text."""
    path = run.pane(sample.instance_id, group_id, rollout_idx)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, errors="replace")
    except OSError as e:
        logger.warning(f"[tmax] pane dump failed for {path}: {e}")


async def _start_entrypoint(sb: Sandbox, command: str, *, workdir: str) -> None:
    """Start the image ENTRYPOINT in the background, as PID 1 would.

    Detached (``setsid``, every fd redirected) so it outlives this exec instead of
    holding it open: the command is typically a script whose tail is ``exec "$@"``,
    which never returns. Best-effort -- a task whose ENTRYPOINT fails scores what it
    scores, and the oracle-validation pass over the corpus already measures that.
    """
    # No cd: Docker starts ENTRYPOINT in the image's own WORKDIR, and the
    # container already puts every exec there (a plain exec and a terminus tmux
    # pane report the same directory), and it is the image's rather than the one
    # data prep guessed. The guess only differs where no Dockerfile WORKDIR exists
    # to read, which is exactly where it is wrong (e.g. an ubuntu image that
    # stands in /root and has no /app).
    rc, _out, err = await sb.exec(
        f"setsid nohup {command} > {_ENTRYPOINT_LOG} 2>&1 < /dev/null &",
        user="root",
        check=False,
        timeout=120,
    )
    if rc != 0:
        logger.warning(
            f"[tmax] entrypoint start returned {rc}: {command[:200]!r} "
            f"stderr={(err or '')[-200:]!r}"
        )
    await asyncio.sleep(_ENTRYPOINT_SETTLE_SEC)


class _RolloutIssueGate:
    """Work-conserving async gate for sibling rollouts in one worker process.

    Every sibling reserves one slot. Waiters are admitted by ascending
    ``sibling_priority`` (group id, then rollout index), so lower-id prompt groups get capacity first,
    but any completed sibling immediately hands its slot to the next waiter. A slow
    sibling therefore occupies only its own slot and cannot leave the worker's other
    slots idle while the gate waits to reassemble a full group.

    This matches open-instruct's environment pool at the relevant boundary: an
    environment is acquired and released per rollout, while prompt-group aggregation
    separately waits for all siblings. The gate is per worker process, not global
    across the RolloutWorker pool.

    Single-event-loop only (no threads): asyncio runs coroutine steps serially, so the
    counter/heap need no lock.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity = capacity
        self._available = capacity
        # Min-heap of (priority, tiebreak, future). tiebreak keeps the heap
        # totally ordered on equal priority (and never compares futures).
        self._waiters: list[tuple[tuple[int, ...], int, asyncio.Future]] = []
        self._tiebreak = itertools.count()
        # Newest training group id this gate has been asked for (-1: none yet).
        self._newest_training_group = -1

    def sibling_priority(
        self, group_id: int, rollout_idx: int, *, non_training: bool = False
    ) -> tuple[int, int, int]:
        """A sibling's admission key. Training and validation siblings: by group id.
        A non_training (student-try) sibling has training priority: it queues as a
        training group arriving now would, after the training groups this gate has
        already seen and ahead of later ones (tries among themselves in arrival order;
        their negative ids grow more negative)."""
        if non_training:
            return (self._newest_training_group, -group_id, rollout_idx)
        if group_id >= 0:
            self._newest_training_group = max(self._newest_training_group, group_id)
        return (group_id, 0, rollout_idx)

    async def acquire_sibling(self, priority: tuple[int, ...]) -> None:
        """Reserve one rollout slot, waiting behind lower-priority siblings."""
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (priority, next(self._tiebreak), fut))
        self._try_admit()  # may grant synchronously if this is now the head and fits
        try:
            await fut
        except asyncio.CancelledError:
            # Granted-then-cancelled: return the slot we were handed.
            # Pending-then-cancelled: the dead future is dropped by _try_admit's
            # done() check, so there is nothing to return.
            if fut.done() and not fut.cancelled():
                self.release()
            else:
                self._try_admit()
            raise

    def backlog(self) -> int:
        """Live waiters minus free slots (negative while slots are idle)."""
        return sum(1 for *_, fut in self._waiters if not fut.done()) - self._available

    def release(self) -> None:
        """Return one sibling slot and immediately admit the next waiter."""
        self._available += 1
        assert self._available <= self._capacity, "rollout gate released too many slots"
        self._try_admit()

    def _try_admit(self) -> None:
        while self._waiters and self._available:
            _, _, fut = heapq.heappop(self._waiters)
            if fut.done():  # cancelled/settled: drop and continue
                continue
            self._available -= 1
            fut.set_result(None)


class TMaxRollouter(Rollouter):
    """Drives a host-side ReAct agent (as root) in a sandbox per sibling, then runs
    the tmax verifier in that same sandbox."""

    # Set by Rollouter.__init__; the class default serves stubs built without it.
    _train_dataset = None

    @dataclass(kw_only=True, slots=True)
    class Config(Rollouter.Config):
        train_dataset: TMaxDataset.Config = field(
            default_factory=lambda: TMaxDataset.Config(seed=42)
        )
        validation_dataset: TMaxDataset.Config = field(
            default_factory=lambda: TMaxDataset.Config(seed=99, shuffle=False)
        )
        rubric: Rubric.Config = field(
            default_factory=lambda: Rubric.Config(
                reward_fns=[RewardTMax.Config(weight=1.0)],
                # RewardTMax returns zero when no verifier reward is present. Run it
                # for every status so failed rollouts remain in RewardTMax metrics.
            )
        )
        # Placeholder env (the agent loop runs in-sandbox; see env.py).
        message_env: TMaxEnv.Config = field(default_factory=TMaxEnv.Config)
        token_env: TokenEnv.Config = field(default_factory=TokenEnv.Config)
        # Centered (mean-baseline only), NOT std-normalized: matches the tmax
        # recipe's ``--advantage_normalization_type centered`` (qwen35_9b.sh).
        # Dividing by the group std amplifies rare-outcome advantages for
        # imbalanced binary-reward groups (e.g. a 30/32-pass group's 2 failures
        # get advantage ~ -3.9), which distorts the gradient and suppresses reward
        # growth; the recipe centers only to keep the advantage in [-1, 1].
        advantage: AdvantageEstimator.Config = field(
            default_factory=lambda: AdvantageEstimator.Config(
                should_std_normalize=False
            )
        )

        # Run knobs as CONFIG (not env), so they are serialized into the W&B run
        # config and each run's differences are visible. config_registry resolves
        # them from the launcher env once; the RolloutWorker pool overrides
        # rollout_concurrency to its per-worker share.
        rollout_concurrency: int = 16
        """Max concurrently-ACTIVE rollouts (per worker process). The pool total is
        num_rollout_workers x this. Each completed sibling immediately releases its
        slot to the next waiting rollout."""

        time_budget_sec: int = 1900
        """Per-rollout agent wall-clock budget (the harness stops after this)."""

        agent_budget_floor_sec: int = _DECLARED_AGENT_BUDGET_FLOOR_SEC
        """Floor on a task's OWN declared budget: ``max(declared, floor)``, so it
        only ever raises a too-small declared budget, never lowers one. Governs the
        TB2.1 eval (those rows declare 360-12000s); tasks that declare nothing use
        ``time_budget_sec`` instead. Defaults to SWE_AGENT_TIMEOUT_FLOOR_SEC (5400);
        the eval recipe pins it so a stray launcher env cannot cap eval budgets."""

        eval_timeout_sec: int = 600
        """Verifier (test.sh) run timeout."""

        reward_mode: str = "sparse"
        """Where a submitted rollout's reward comes from.

        ``sparse`` is the tmax/RTS verifier contract: the binary reward.txt, which is
        1 only when EVERY test passed. ``dense`` uses the same verifier run's CTRF
        per-test pass fraction instead, so a 3-of-4 rollout scores 0.75; tasks whose
        verifier writes no CTRF report keep their sparse value (counted in
        ``rollout/dense_fallback_frac``). Either way an unsubmitted rollout scores 0.

        Dense is not a free relabel. RTS partial credit is reachable without solving
        the task (``check_01`` only asserts an artifact exists), and it makes far
        fewer groups zero-std, so ``drop_zero_std_reward_groups`` keeps a different
        (larger) set of prompts -- a training-dynamics change, not just a rescale.
        """

        shadow_grade_unsubmitted: bool = False
        """Run the verifier on a rollout that ended without submitting (context,
        time or turn limit) and record the verdict, without changing its reward.

        Harbor / TB-2.x grade every trial whether or not the agent submitted; tmax
        scores an unsubmitted rollout 0 without looking. The shadow verdict measures
        how many of those zeros were actually solved: it lands in the rollout record
        (``verifier.shadow``) and in ``rollout/shadow_unsubmitted_pass_frac`` and
        ``rollout/shadow_reward_mean`` (the solve rate under the grade-everything
        rule), for training and validation alike. Costs one verifier run per
        unsubmitted rollout, inside the eval share of the rollout's guard.
        """

        eval_shadow_grade_timeouts: bool = True
        """``shadow_grade_unsubmitted`` for validation rollouts that ended on their
        time budget. Those finish last, so their shadow grade sits on the pass's
        critical path; off skips it (they almost never pass)."""

        grade_unsubmitted: bool = False
        """Score a training rollout that ended without submitting (context, time or
        turn limit, exited terminal) at its verifier verdict instead of 0, as
        ``eval_grade_unsubmitted`` does for validation. Rule-terminated endings stay
        0. A context-limit rollout's last turn, cut off by the context wall, is
        left out of training whatever the verdict."""

        eval_grade_unsubmitted: bool = False
        """Score a validation rollout that ended without submitting (context, time
        or turn limit, exited terminal) at its verifier verdict, as Harbor / TB-2.x
        do: their trial runs the verifier after an agent timeout as well. Training
        rollouts and rule-terminated endings are unchanged.
        ``rollout/strict_reward_mean`` keeps the submit-only score, comparable with
        validation before this option."""

        evolution_harder_ratio: float = 1.0
        """Minimum solved fraction for sparse-reward hardening; dense keeps its
        existing zero-variance rule. Must be in (0, 1]. Mixed groups still train.
        """

        evolution_min_scored: int = 2
        """Fewest scored siblings (not infra-failed, not ended by a strict rule) a
        training group needs before it emits an evolution signal in either
        direction. The evolve loop applies its own floor to easier signals
        (EVOLVE_EASIER_MIN_SCORED_ATTEMPTS); keep the two equal."""

        evolution_easier_ratio: float = 0.0
        """Maximum solved fraction for simplification. Must be in
        [0, evolution_harder_ratio).

        A threshold on solves rather than "every reward is 0", so that the
        question is "did anything solve it" and does not depend on what a failure
        scored. SWE_WRONG_SUBMIT_PENALTY is the switch that changes that: it
        scores a graded-wrong submit negative, and the old test would then read a
        group that solved nothing as neither all-zero nor at the harder ratio and
        emit no signal in either direction. No run has set it (checked across
        this root's launch.json files), so that was latent, not observed.
        """

        max_context_tokens: int = 32768
        """Model context budget for the adapter session."""

        eval_max_context_tokens: int = 0
        """Context budget for validation rollouts. 0 (default) uses
        ``max_context_tokens``. Set it together with the eval generators'
        ``max_model_len`` (``Controller.Config.eval_generator_max_model_len``) when
        validation runs a longer context than training."""

        eval_max_turns: int = 0
        """Turn cap for validation rollouts. 0 (default) keeps the harness default
        (TMAX_TERMINUS_MAX_TURNS); -1 removes the cap, leaving the agent time budget
        as the only bound."""

        eval_agent_budget_cap_sec: int = 0
        """Upper bound on a validation rollout's agent budget (0 = off). Caps the
        per-task budgets that run past the default (TB-2.1 declares up to 12000 s);
        a pass lasts as long as its slowest rollout."""

        eval_verifier_budget_cap_sec: int = 0
        """Upper bound on a validation rollout's grader budget, shadow grades
        included (0 = off). No solved TB-2.1 trial graded past ~860 s, while hung
        graders ran to 1800 s and held the pass open."""

        eval_agent: str = ""
        """Harness for validation rollouts (a name in ``harnesses.HARNESSES``).
        "" (default) keeps TMAX_AGENT, the training harness. A row's own
        ``metadata.agent`` overrides both."""

        adapter_bind_host: str = "127.0.0.1"
        """Host the adapter's HTTP server binds when a harness dials
        ``adapter.url`` (``HarnessSpec.serves_http``). A Daytona sandbox reaches
        it through the file relay, so loopback suffices there."""

        strict_opening: bool = False
        """Strict opening rule for training rollouts: a turn the Terminus-2 parser
        rejects (no ``<response>``, plain text, no ``<commands>``) before the
        policy's first usable turn (a command or a completion signal) ends the
        episode at that turn with no grading, so it scores 0. The turn stays the
        last of the trajectory and trains with the rollout's advantage; no re-ask
        is generated. Later rejected turns get Terminus-2's re-ask as usual, and
        warning-only turns (empty commands) never trigger it. Such rollouts are
        left out of the evolution signal. Targets the absorbing turn-0 format
        drift without touching long or mid-episode turns. Only the terminus
        harness honors it."""

        format_streak_limit: int = 0
        """Training rollouts end as a strict ``format_error`` after this many
        consecutive rejected turns (0 = off); validation never applies it. Cuts
        the collapse where the policy answers "Okay" to the format-error message
        for hundreds of turns. Only the miniswe harness honors it."""

        eval_strict_opening: bool = False
        """``strict_opening`` for validation groups. Off by default so validation
        scores stay comparable with upstream Terminus-2 numbers."""

        eval_context_notice: bool = True
        """Show terminus's context-budget notices in validation. Off, a validation
        rollout sees no budget warning or status line; training keeps them."""

        length_penalty: bool = False
        """In-group length penalty on solved training rollouts (off by default).

        A port of MiMo's ``compute_group_length_penalty`` (XiaomiMiMo/verl,
        ``verl/utils/length_penalty.py``). In a training group whose solved fraction
        exceeds ``length_penalty_min_pass_rate``, each solve's length is compared
        with the median of the group's solves on two signals, turns and the
        policy's own generated tokens (tool and terminal output excluded); the
        larger relative excess ``(value - median) / median`` counts. Nothing is
        taken below ``length_penalty_deadzone``; above it the penalty ramps
        convexly (``max * t**exponent``) and reaches ``length_penalty_max`` at
        ``length_penalty_saturate``. Failed rollouts and validation are never
        shaped. All-solved groups are shaped too, so a task still solved at 90
        turns by some siblings and 20 by others is pulled toward the short solves.

        A solve is a full reward of 1; the penalty never exceeds 1 - a solve still
        outranks every failure and still counts as solved (reward > 0).
        """

        length_penalty_max: float = 0.1
        """Largest amount taken from a solve's reward (MiMo general: 0.1)."""

        length_penalty_deadzone: float = 0.3
        """Relative excess over the group median at or below which nothing is taken."""

        length_penalty_saturate: float = 1.0
        """Relative excess at which the full ``length_penalty_max`` is taken (2x median)."""

        length_penalty_exponent: float = 1.5
        """Convexity of the ramp between deadzone and saturate; must be >= 1."""

        length_penalty_min_pass_rate: float = 0.5
        """Skip a group unless its solved fraction is strictly greater than this."""

    def __init__(self, config: Config) -> None:
        # Before super(), which builds the datasets: a typo in a knob that changes
        # what reward means should fail on the spot, not behind a data error.
        if config.reward_mode not in _REWARD_MODES:
            raise ValueError(
                f"reward_mode must be one of {sorted(_REWARD_MODES)}, got "
                f"{config.reward_mode!r}"
            )
        if not 0 < config.evolution_harder_ratio <= 1:
            raise ValueError("evolution_harder_ratio must be in (0, 1]")
        # Strictly below the harder ratio: at equality one solved fraction asks for
        # both directions at once, and which one it got would come down to the
        # order of the branches below.
        if not 0 <= config.evolution_easier_ratio < config.evolution_harder_ratio:
            raise ValueError(
                "evolution_easier_ratio must be in [0, evolution_harder_ratio)"
            )
        if not 0 <= config.length_penalty_max < 1:
            raise ValueError("length_penalty_max must be in [0, 1)")
        if not 0 <= config.length_penalty_deadzone < config.length_penalty_saturate:
            raise ValueError(
                "length_penalty_deadzone must be in [0, length_penalty_saturate)"
            )
        if config.length_penalty_exponent < 1:
            raise ValueError("length_penalty_exponent must be >= 1")
        if not 0 <= config.length_penalty_min_pass_rate <= 1:
            raise ValueError("length_penalty_min_pass_rate must be in [0, 1]")
        super().__init__(config)
        # Training and evaluation share Terminus unless a run explicitly selects
        # another scaffold with its corresponding action format.
        # Each name resolves here, importing the module that registers its
        # agent, so a misspelled harness fails at startup.
        self._agent_name = resolve_harness(
            os.environ.get("TMAX_AGENT", DEFAULT_HARNESS)
        ).name
        self._eval_agent_name = (
            resolve_harness(config.eval_agent).name
            if config.eval_agent
            else self._agent_name
        )
        self._adapter_bind_host = config.adapter_bind_host
        self._adapter_served = False
        self._time_budget_sec = config.time_budget_sec
        self._agent_budget_floor_sec = config.agent_budget_floor_sec
        self._eval_timeout_sec = config.eval_timeout_sec
        self._max_context_tokens = config.max_context_tokens
        self._eval_max_context_tokens = (
            config.eval_max_context_tokens or config.max_context_tokens
        )
        if config.eval_max_turns < -1:
            raise ValueError(
                f"eval_max_turns must be -1 (no cap), 0 (default) or positive, got "
                f"{config.eval_max_turns}"
            )
        self._eval_max_turns = config.eval_max_turns
        self._eval_agent_budget_cap_sec = config.eval_agent_budget_cap_sec
        self._eval_verifier_budget_cap_sec = config.eval_verifier_budget_cap_sec
        self._strict_opening = config.strict_opening
        self._format_streak_limit = config.format_streak_limit
        self._eval_strict_opening = config.eval_strict_opening
        self._eval_context_notice = config.eval_context_notice
        if (
            not resolve_harness(self._agent_name).strict_rules and self._strict_opening
        ) or (
            not resolve_harness(self._eval_agent_name).strict_rules
            and self._eval_strict_opening
        ):
            logger.warning(
                f"[tmax] the strict opening rule is set but the harness "
                f"(TMAX_AGENT={self._agent_name}, eval {self._eval_agent_name}) does "
                f"not implement them; they have no effect"
            )
        self._reward_mode = config.reward_mode
        self._evolution_harder_ratio = config.evolution_harder_ratio
        self._evolution_easier_ratio = config.evolution_easier_ratio
        self._evolution_min_scored = max(2, config.evolution_min_scored)
        self._length_penalty = config.length_penalty
        self._length_penalty_max = config.length_penalty_max
        self._length_penalty_deadzone = config.length_penalty_deadzone
        self._length_penalty_saturate = config.length_penalty_saturate
        self._length_penalty_exponent = config.length_penalty_exponent
        self._length_penalty_min_pass_rate = config.length_penalty_min_pass_rate
        # The CTRF read is one extra sandbox exec per graded rollout, and the Daytona
        # API rate limit is the throughput ceiling at high rollout concurrency -- so
        # it is opt-in for metrics, and mandatory when it feeds the reward.
        self._read_ctrf = (
            self._reward_mode == "dense"
            or os.environ.get("TMAX_CTRF_DIAGNOSTICS", "0") == "1"
        )
        self._shadow_grade_unsubmitted = config.shadow_grade_unsubmitted
        self._eval_shadow_grade_timeouts = config.eval_shadow_grade_timeouts
        self._eval_grade_unsubmitted = config.eval_grade_unsubmitted
        self._grade_unsubmitted = config.grade_unsubmitted
        # Whole-rollout wall-clock guard: agent budget + eval + boot buffer.
        # Fallback guard; a rollout whose task declares its own budget derives its
        # own (see _agent_budget_sec / _guard_for).
        self._guard_sec = self._guard_for(self._time_budget_sec)
        # Per-worker rollout-issue gate (one rollouter per worker proc). Each sibling
        # holds one slot, matching open-instruct's per-rollout environment acquire and
        # release. Ordering is per worker. The controller pins group-loop lanes to
        # workers, and each gate prioritizes the groups claimed by its lanes.
        self._rollout_gate = _RolloutIssueGate(config.rollout_concurrency)
        self._adapter: AnthropicAdapter | None = None
        self._adapter_lock = asyncio.Lock()

    async def _ensure_adapter(self, renderer: Renderer) -> AnthropicAdapter:
        if self._adapter is None:
            async with self._adapter_lock:
                if self._adapter is None:
                    # Direct in-process use: build the adapter for its Anthropic
                    # translation + TITO turn capture, but do NOT start() an HTTP
                    # server -- an in-process harness calls adapter.complete() directly
                    # (no loopback HTTP, no per-worker port).
                    self._adapter = AnthropicAdapter(renderer=renderer)
        return self._adapter

    async def _serve_adapter(self, adapter) -> None:
        """Start ``adapter``'s HTTP server, once per process, for a harness that
        runs inside the sandbox and dials ``adapter.url``
        (``HarnessSpec.serves_http``); the other harnesses keep the in-process
        path and never start it.

        Each rollout worker is its own process with its own adapter, so the port
        is a free one picked here, on ``Config.adapter_bind_host``."""
        if self._adapter_served:
            return
        async with self._adapter_lock:
            if self._adapter_served:
                return
            adapter.host = self._adapter_bind_host
            for attempt in range(5):
                with socket.socket() as probe:
                    probe.bind((adapter.host, 0))
                    adapter.port = probe.getsockname()[1]
                try:
                    await adapter.start()
                    break
                except OSError:
                    # Another process took the port between the probe and bind.
                    if attempt == 4:
                        raise
            self._adapter_served = True

    async def run_group_rollouts(
        self,
        *,
        generate_fn: GenerateFn,
        sample: TMaxSample,
        group_id: int,
        group_size: int,
        sampling: "SamplingConfig",
        renderer: Renderer,
        non_training: bool = False,
        max_turns: int | None = None,
    ) -> RolloutGroup:
        """Run + grade one prompt group of terminal-agent rollouts.

        ``non_training`` (student tries; needs a negative ``group_id``): never
        trained or reported as validation, yet run exactly as training runs --
        training harness, budgets, turn cap, strict rules and scoring -- and
        queued with training priority. ``max_turns`` overrides its turn cap.
        """
        if non_training and group_id >= 0:
            raise ValueError("non_training rollouts need a negative group id")
        if max_turns is not None and not non_training:
            raise ValueError("max_turns overrides only non_training rollouts")
        self._validate_row_agent(sample)
        adapter = await self._ensure_adapter(renderer)

        rollout_tasks = [
            asyncio.create_task(
                _compact_when_done(self._run_agent_rollout(
                    adapter=adapter,
                    generate_fn=generate_fn,
                    sample=sample,
                    group_id=group_id,
                    rollout_idx=i,
                    # Match Rollouter: siblings need distinct request RNG seeds.
                    sampling=(
                        sampling
                        if sampling.seed is None
                        else replace(
                            sampling, seed=sample_seed(sampling.seed, group_id, i)
                        )
                    ),
                    renderer=renderer,
                    **(
                        {"non_training": True, "max_turns_override": max_turns}
                        if non_training
                        else {}
                    ),
                )),
                name=f"tmax_rollout_{group_id}_{i}",
            )
            for i in range(group_size)
        ]
        try:
            results = await asyncio.gather(*rollout_tasks)
        except BaseException:
            # Parent cancellation already propagates through gather. A child exception
            # does not, so let the other rollouts finish. In both cases drain without a
            # second cancel, which could interrupt an in-progress sandbox teardown.
            await asyncio.gather(*rollout_tasks, return_exceptions=True)
            raise
        rollouts = [rollout for rollout, _, _, _, _ in results]
        for rollout in rollouts:
            _expand_turns(rollout)
        submitted_flags = [submitted for _, submitted, _, _, _ in results]
        fmt_errors_list = [fmt for _, _, fmt, _, _ in results]
        finish_reasons = [fr for _, _, _, fr, _ in results]
        sandbox_diagnostics = [diagnostics for _, _, _, _, diagnostics in results]

        # Fraction of siblings that never emitted the submit marker (errored or ran to
        # the budget without submitting) -> the verifier never runs -> auto reward 0.
        # Mirrors open-instruct's val/non_submitting_completion_fraction; a high value
        # means the scaffold (not the task difficulty) is capping reward.
        nonsubmit_frac = 1.0 - sum(submitted_flags) / len(submitted_flags)
        # Format errors (malformed tool-calls) per rollout + fraction of rollouts that
        # hit any -- surfaces the harness's parse-failure rate on wandb.
        fmt_errors_mean = sum(fmt_errors_list) / len(fmt_errors_list)
        fmt_error_frac = sum(1.0 for f in fmt_errors_list if f > 0) / len(
            fmt_errors_list
        )
        # How each sibling's loop ended (AgentRun.finish_reason), as a
        # per-reason fraction of the group. Surfaces the stop-reason split on wandb:
        # submit vs turn-cap vs time-budget wall vs early-stop vs rollout error
        # (the "error" bucket covers timeout/exception paths where the loop never
        # returned). The five fracs sum to 1.0 per group.
        finish_metrics = _finish_reason_metrics(finish_reasons)
        sandbox_metrics = _sandbox_issue_metrics(
            [diagnostics.issue_counts for diagnostics in sandbox_diagnostics]
        )
        timing_metrics = _timing_metrics(
            [diagnostics.timing for diagnostics in sandbox_diagnostics]
        )
        infra_failed_flags = [
            diagnostics.infra_failed for diagnostics in sandbox_diagnostics
        ]
        infra_failed_frac = sum(infra_failed_flags) / len(infra_failed_flags)
        group_metrics = [
            m.Metric("rollout/nonsubmit_frac", m.Mean(nonsubmit_frac)),
            m.Metric("rollout/format_errors_mean", m.Mean(fmt_errors_mean)),
            m.Metric("rollout/format_error_frac", m.Mean(fmt_error_frac)),
            *_format_breakdown_metrics(
                [rollout.diagnostics.get("format_breakdown") for rollout in rollouts]
            ),
            m.Metric("rollout/infra_failed_frac", m.Mean(infra_failed_frac)),
            m.Metric(
                "rollout/infra_failed_group_frac",
                m.Mean(1.0 if any(infra_failed_flags) else 0.0),
            ),
            *finish_metrics,
            *_rule_termination_metrics(rollouts),
            *_verifier_network_metrics(rollouts),
            *_verifier_disk_metrics(rollouts),
            *_platform_mask_metrics(rollouts),
            *_script_mix_metrics(rollouts),
            *sandbox_metrics,
            *timing_metrics,
        ]
        if self._shadow_grade_unsubmitted:
            group_metrics += _shadow_grade_metrics(rollouts)
        if (
            getattr(self._train_dataset, "_reinsert_window", 0)
            and group_id >= 0
            and not non_training
        ):
            # Share of training groups that are hot-reload re-insertions.
            group_metrics.append(
                m.Metric(
                    "hotreload/reinserted_frac",
                    m.Mean(1.0 if is_reinserted(sample) else 0.0),
                )
            )
        if self._eval_grade_unsubmitted and group_id < 0 and not non_training:
            group_metrics.append(_strict_reward_metric(rollouts))
        if self._read_ctrf:
            group_metrics += _ctrf_metrics(
                [rollout.diagnostics.get("ctrf") for rollout in rollouts]
            )
        if self._reward_mode == "dense":
            # Keep the binary reward visible while dense drives training, so the two
            # curves are comparable within one run, and surface how often the CTRF
            # report was missing (those rollouts silently keep the sparse value).
            group_metrics += [
                m.Metric(
                    "rollout/sparse_reward_mean",
                    m.Mean.from_list(
                        [rollout.diagnostics["sparse_reward"] for rollout in rollouts]
                    ),
                ),
                m.Metric(
                    "rollout/dense_fallback_frac",
                    m.Mean.from_list(
                        [
                            float(rollout.diagnostics["dense_fallback"])
                            for rollout in rollouts
                        ]
                    ),
                ),
            ]

        # Standard scoring + advantage path (mirrors Rollouter.run_group_rollouts).
        outputs = await self.score_group(rollouts, sample)
        for rollout, output in zip(rollouts, outputs, strict=True):
            rollout.reward = output.reward
            rollout.reward_breakdown = output.reward_breakdown
        # Keyed by the harness the rollouts record having run (one per group).
        ran = {r.diagnostics.get("agent") for r in rollouts}
        if group_id < 0 and not non_training and len(ran) == 1 and None not in ran:
            group_metrics += _harness_metrics(group_id, sample, ran.pop(), rollouts)

        # An infrastructure failure is not a verdict on the policy, so it must not
        # become one. Holding the sibling at reward 0 (as Open-Instruct does) is
        # harmless only for a sandbox that never booted; the infra timeouts that
        # dominate carry many turns of completion tokens, and centered advantage
        # would give those turns 0 minus the group mean -- a
        # negative advantage training the policy away from behavior nothing
        # established was wrong -- and drags the baseline down for its siblings.
        #
        # NaN is "no verdict", distinct from 0.0 = "verdict: failed"; the advantage
        # estimator and the sample builder both drop it before computing any group
        # statistic, so a group of 8 with one infra failure baselines over the
        # surviving 7. Validation retains the raw 0.0 and infra_failed diagnostic.
        # The controller withholds aggregate scores if any attempt is unscored;
        # the trace recorder preserves every trial and marks the summary invalid.
        if group_id >= 0 and any(infra_failed_flags):
            for rollout, infra_failed in zip(rollouts, infra_failed_flags, strict=True):
                if infra_failed:
                    rollout.reward = math.nan
            logger.warning(
                f"[tmax] group={group_id}: "
                f"{sum(infra_failed_flags)}/{len(infra_failed_flags)} "
                f"unscored failures excluded from the advantage baseline"
            )

        if group_id >= 0 and self._length_penalty:
            group_metrics += self._apply_length_penalty(rollouts)

        # Group reward-shape metrics. With evolution_harder_ratio < 1, evolution
        # additionally hardens high-success mixed groups; these metrics retain
        # their zero-variance meaning rather than counting every evolution trigger.
        # Filter to scored rollouts
        # (is_scored) so an infra-failed sibling's NaN reward is excluded -- statistics
        # .pstdev raises on NaN under Python 3.12. Training groups only (group_id >= 0).
        if group_id >= 0:
            ev_rewards = [r.reward for r in rollouts if is_scored(r)]
            ev_zero_std = len(ev_rewards) >= 2 and statistics.pstdev(ev_rewards) == 0.0
            ev_all_pass = ev_zero_std and ev_rewards[0] > 0
            ev_all_fail = ev_zero_std and not ev_all_pass
            group_metrics += [
                m.Metric("rollout/zero_std_group_frac", m.Mean(float(ev_zero_std))),
                m.Metric("rollout/all_fail_group_frac", m.Mean(float(ev_all_fail))),
                m.Metric("rollout/all_pass_group_frac", m.Mean(float(ev_all_pass))),
            ]

        group = RolloutGroup(
            group_id=group_id,
            rollouts=rollouts,
            metrics=group_metrics,
        )
        advantages = self.advantage_estimator(group)
        for rollout, advantage in zip(group.rollouts, advantages, strict=True):
            rollout.advantage = advantage
        self._maybe_emit_evolution_signal(sample, rollouts)
        return group

    def _guard_for(self, budget_sec: int, verifier_sec: int | None = None) -> int:
        """Whole-rollout wall-clock guard for an agent budget: + verifier + boot.

        ``verifier_sec`` is the grader's own budget for this task. It must be the
        SAME value the grade call gets: a guard built on the configured default
        while the grader runs on a task's declared 12000s kills the rollout mid-grade
        and scores it as an infrastructure failure.
        """
        if verifier_sec is None:
            verifier_sec = self._eval_timeout_sec
        return budget_sec + verifier_sec + 300

    async def _read_ctrf_quietly(self, sandbox, rollout_id: str) -> dict | None:
        """The verifier's per-test CTRF report, read while the sandbox is up.

        Failures are swallowed: `sandbox.exec` raises when the sandbox is gone or
        the API errors, and the enclosing handler would otherwise turn that into
        reward=0 + infra_failed for an already-graded rollout. In dense mode a
        failed read is a fallback to the sparse reward, never a lost rollout."""
        if not self._read_ctrf:
            return None
        try:
            return await read_ctrf_report(sandbox)
        except Exception as e:
            logger.warning(
                f"[tmax] {rollout_id}: ctrf read failed ({type(e).__name__}: {e})"
            )
            return None

    async def _grade_separate(
        self,
        sandbox,
        sample: TMaxSample,
        *,
        verifier_sec: int,
        diagnostics: dict,
        rollout_id: str,
        labels: dict[str, str],
    ) -> tuple[float, dict | None]:
        """Grade in a separate verifier sandbox (grading.grade_separate); the
        CTRF report is read there, before that sandbox closes."""
        ctrf: dict | None = None

        async def read_report(verifier_sb) -> None:
            nonlocal ctrf
            ctrf = await self._read_ctrf_quietly(verifier_sb, rollout_id)

        reward = await grade_separate(
            sandbox,
            sample.tmax,
            workdir=sample.workdir,
            boot=boot_agent_sandbox,
            timeout_sec=verifier_sec,
            diagnostics=diagnostics,
            labels=labels,
            after=read_report,
        )
        return reward, ctrf

    def _apply_length_penalty(self, rollouts: list[Rollout]) -> list[m.Metric]:
        """Shape a training group's solves by length relative to the group median.

        See ``Config.length_penalty``. Runs after the infra-failure NaN pass and
        before the group metrics and the advantage, so both see shaped rewards.
        """
        scored = [rollout for rollout in rollouts if is_scored(rollout)]
        solved = [rollout for rollout in scored if rollout.reward >= 1.0]
        if not solved or len(solved) / len(scored) <= self._length_penalty_min_pass_rate:
            return []
        signals = [
            (
                float(len(rollout.turns)),
                float(sum(len(turn.completion_token_ids) for turn in rollout.turns)),
            )
            for rollout in solved
        ]
        anchors = [statistics.median(values) for values in zip(*signals)]
        span = self._length_penalty_saturate - self._length_penalty_deadzone
        penalties = []
        for rollout, values in zip(solved, signals, strict=True):
            excess = max(
                (
                    max(0.0, (value - anchor) / anchor)
                    for value, anchor in zip(values, anchors, strict=True)
                    if anchor > 0
                ),
                default=0.0,
            )
            penalty = 0.0
            if excess > self._length_penalty_deadzone:
                t = min((excess - self._length_penalty_deadzone) / span, 1.0)
                penalty = self._length_penalty_max * t**self._length_penalty_exponent
            rollout.diagnostics["length_penalty"] = penalty
            rollout.diagnostics["generated_tokens"] = int(values[1])
            rollout.reward = 1.0 - penalty
            penalties.append(penalty)
        return [
            m.Metric("rollout/length_penalty_mean", m.Mean.from_list(penalties)),
            m.Metric(
                "rollout/length_penalty_applied_frac",
                m.Mean.from_list([float(p > 0) for p in penalties]),
            ),
        ]

    # Extra initial guard headroom for the sandbox-creation queue. After a restart
    # every rollout boots a sandbox at once and the creation queue runs tens of
    # minutes deep; without this most rollouts burn their entire guard in that
    # queue and die with turns=0. The guard is rescheduled back down to _guard_for(budget) the moment the sandbox
    # is up, so this allowance never extends a rollout that actually started.
    _SANDBOX_BOOT_ALLOWANCE_SEC: int = int(
        os.environ.get("SWE_SANDBOX_BOOT_ALLOWANCE_SEC", "2700")
    )

    def _agent_budget_sec(self, sample: TMaxSample) -> int:
        """Wall-clock budget for this task's agent, in seconds.

        A task that declares its own budget (TB2.1) gets
        ``max(declared, _DECLARED_AGENT_BUDGET_FLOOR_SEC)`` -- the floor only ever
        raises, so a task asking for more keeps its own value. The declared numbers are
        sized for a human or a fast local runner, not for a 120-turn Terminus-2 episode
        whose wall clock is ~98% in-sandbox command execution.

        A task that declares nothing (RTS, TerminalWorld) gets the configured
        ``time_budget_sec`` unchanged: training throughput is a launcher decision, and
        raising it there would triple the wall clock of every rollout that currently
        stops at the budget (47% of them, measured on a TB-2.0 pass).
        """
        declared = sample.agent_timeout_sec
        if declared is None:
            return self._time_budget_sec
        return max(int(declared), self._agent_budget_floor_sec)

    def _verifier_budget_sec(self, sample: TMaxSample) -> int:
        """Wall-clock budget for this task's GRADER, in seconds.

        The grader is the benchmark's own test.sh, and Harbor states its budget per
        task -- 360s to 12000s across TB-2.1's 89 tasks. Passing one configured value
        to all of them scores a task 0 for being slow rather than for being wrong:
        at ``TMAX_EVAL_TIMEOUT_SEC=600`` that is 87 of the 89, and no value covers the
        suite without also being absurd for the tasks that grade in a minute.

        ``eval_timeout_sec`` becomes the FLOOR, mirroring ``_agent_budget_sec``: a
        declared budget only ever raises it. The declared numbers are sized for the
        benchmark's reference runner, and our sandbox is a 1-vCPU Daytona box for 83
        of these tasks, so the floor is what keeps a task that declares 360s from
        being graded on a machine slower than the one that number was measured on.
        A corpus that declares nothing (RTS, TerminalWorld) is unaffected.
        """
        declared = sample.verifier_timeout_sec
        if declared is None:
            return self._eval_timeout_sec
        return max(int(declared), self._eval_timeout_sec)

    def get_training_sample(self) -> TMaxSample:
        # Runs in a worker thread after the controller frees a group slot, so a
        # wait here holds back only the next group's rollouts.
        if _SYNC_WAIT_FOR_REWRITES and _wait_for_rewrites():
            reload = getattr(self._train_dataset, "_maybe_reload", None)
            if reload is not None:
                reload(min_interval_sec=0.0)
        return super().get_training_sample()

    def training_sample_from_row(self, row: dict) -> TMaxSample:
        """A row parsed as the training dataset parses it (tmux bake included),
        without touching the dataset's stream position or lineage (student tries)."""
        from backbone.torchtitan.tmax.data import (
            _parse_sample_row,
            bake_tmux_dockerfile,
        )

        sample = _parse_sample_row(row)
        if getattr(self._train_dataset, "_bake_tmux", False):
            sample = replace(
                sample, dockerfile=bake_tmux_dockerfile(sample.dockerfile, sample.image)
            )
        return sample

    def rollout_backlog(self) -> int:
        """Attempts waiting for a slot of this process's rollout gate, minus its
        free slots: negative while slots are idle (streaming validation reads it)."""
        return self._rollout_gate.backlog()

    def _maybe_emit_evolution_signal(
        self, sample: TMaxSample, rollouts: list[Rollout]
    ) -> None:
        """Request easier all-fail tasks and harder high-success tasks.

        Sparse rewards use the configured solved fraction over scored attempts,
        with at least two scores. Dense rewards retain the zero-variance rule.
        Emitting a signal does not remove the group or change its advantages.

        The signal is one small JSON under the run's ``signals/`` that names the
        scored siblings' rollout records; those are already on disk, each
        written by this same process when its rollout finished, and the loop
        hardlinks them into the rewrite's package. Written beside the directory
        as ``.incoming`` and renamed in (``layout.write_json_atomic``): the loop
        treats any ``*.json`` there as pending work and returns from its wait
        the moment one appears, and a file it could open half-written was
        re-read at millisecond cadence for its whole 60 s grace window, each
        miss logged. ``SWE_EVOLUTION_SIGNALS=0`` switches the signal off.
        Best-effort; never raises into the rollout.

        A rewritten revision (rev > 0) whose whole group failed to build its
        sandbox gets no verdict at all; ``_track_build_failure`` asks for a
        revert instead.
        """
        run = _run_dir()
        if run is None:
            return
        if rollouts and rollouts[0].group_id < 0:  # validation prompts, never trained
            return
        if getattr(sample, "evolve_frozen", False):  # pinned copy, never rewritten
            return
        if os.environ.get("SWE_EVOLUTION_SIGNALS", "1") != "1":
            return
        try:
            if int(sample.rev or 0) > 0 and self._track_build_failure(
                run, sample, rollouts
            ):
                return
            # is_scored (not "is not None"): an infra-failed sibling carries a NaN
            # reward, and statistics.pstdev raises on NaN under Python 3.12.
            # A rollout a strict rule ended is a verdict on its format, not on the
            # task: like an infra failure it is neither a solve nor an attempt.
            scored = [
                r
                for r in rollouts
                if is_scored(r)
                and r.diagnostics.get("finish_reason") not in _RULE_TERMINATED_REASONS
            ]
            rewards = [r.reward for r in scored]
            if len(rewards) < self._evolution_min_scored:
                return
            solved = sum(reward > 0 for reward in rewards)
            # How much of the group solved it, which is what both directions are
            # thresholds on. Counting solves rather than testing each reward
            # against 0 keeps the question independent of what a failure scored:
            # a wrong-submit penalty makes a failure negative, not zero.
            fraction = solved / len(rewards)
            at_floor = fraction <= self._evolution_easier_ratio
            if self._reward_mode == "dense":
                # Positive partial credit is not a solve rate; preserve the dense
                # policy rather than applying a binary-success knob to it.
                if statistics.pstdev(rewards) != 0.0:
                    return
            elif not at_floor and fraction < self._evolution_harder_ratio:
                return
            group_id = rollouts[0].group_id
            # No special case for a group that took no turn anywhere: an attempt
            # the harness could not score carries NaN and is filtered out by
            # is_scored above, so whatever reaches this point was scored, and a
            # scored zero is a verdict on the task.
            passed = not at_floor
            layout.write_json_atomic(
                run.signal(sample.instance_id, group_id),
                {
                    "task": sample.instance_id,
                    "rev": sample.rev,
                    "version": getattr(sample, "version", "") or None,
                    "run": run.name,
                    "group": group_id,
                    "direction": "harder" if passed else "easier",
                    "solved": solved,
                    "total": len(rewards),
                    "created": layout.stamp(),
                    # The scored siblings' records in rollout order: the attempts
                    # the verdict is over, so len(attempts) == total while
                    # records are on. An infra-failed sibling's record exists
                    # but is not an attempt at the task.
                    "attempts": [
                        r.diagnostics["record"]
                        for r in scored
                        if r.diagnostics.get("record")
                    ],
                },
            )
        except Exception as e:  # noqa: BLE001 -- bookkeeping must not kill a rollout
            logger.warning(
                f"[tmax] evolution signal failed for {sample.instance_id}: {e}"
            )

    def _track_build_failure(
        self, run: layout.Run, sample: TMaxSample, rollouts: list[Rollout]
    ) -> bool:
        """Count a rewritten revision's groups that all failed to build; on the
        ``_REVERT_AFTER_BUILD_FAILURES``-th in a row write a ``revert`` signal.
        True when the group was such a failure (no other signal applies).

        Any other group of the same (task, rev) resets the count. The count is
        a small json in the base run directory, not in memory: a task's groups
        land on any of the rollout workers, which share only the run directory,
        and the base run outlives a controller restart. Two workers finishing
        the same (task, rev) at once can lose an increment, which only delays
        a revert.
        """
        counter = run.base.build_failures(sample.instance_id, int(sample.rev))
        errors = [_setup_build_error(r) for r in rollouts]
        if not rollouts or any(e is None for e in errors):
            counter.unlink(missing_ok=True)
            return False
        group_id = rollouts[0].group_id
        try:
            state = json.loads(counter.read_text())
        except FileNotFoundError:
            state = {}
        groups = [*state.get("groups", []), group_id]
        if len(groups) < _REVERT_AFTER_BUILD_FAILURES:
            layout.write_json_atomic(
                counter,
                {
                    "task": sample.instance_id,
                    "rev": sample.rev,
                    "groups": groups,
                    "updated": layout.stamp(),
                },
            )
            return True
        # Daytona's BUILD_FAILED text names the failed Dockerfile step.
        tail = next((e for e in errors if "BUILD_FAILED" in e), errors[-1])
        layout.write_json_atomic(
            run.signal(sample.instance_id, group_id),
            {
                "task": sample.instance_id,
                "rev": sample.rev,
                "version": getattr(sample, "version", "") or None,
                "run": run.name,
                "group": group_id,
                "direction": "revert",
                "reason": "build_failed",
                "consecutive_build_failures": len(groups),
                "failed_groups": groups,
                "build_error_tail": tail[-_BUILD_ERROR_TAIL:],
                # No attempt reached the task, so nothing was scored.
                "solved": 0,
                "total": 0,
                "attempts": [],
                "infra_failed": len(rollouts),
                "records": [
                    r.diagnostics["record"]
                    for r in rollouts
                    if r.diagnostics.get("record")
                ],
                "created": layout.stamp(),
            },
        )
        counter.unlink(missing_ok=True)
        logger.warning(
            f"[tmax] {sample.instance_id} r{sample.rev}: {len(groups)} groups in a "
            f"row failed to build (groups {groups}); revert signal written"
        )
        return True

    @staticmethod
    def _message_text(message: object) -> str:
        """Flatten a chat message to the text a human reading the trajectory sees."""
        if isinstance(message, str):
            return message
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, list):
                return "\n".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            return str(content or "")
        return "" if message is None else str(message)

    @staticmethod
    def _validate_row_agent(sample: TMaxSample) -> None:
        """Resolve the harness a row names, so a row naming an unknown one fails
        its group here, before any sandbox boots."""
        if sample.agent:
            resolve_harness(sample.agent)

    def _harness_for(
        self, sample: TMaxSample, group_id: int, *, non_training: bool = False
    ) -> HarnessSpec:
        """The harness a rollout of ``sample`` runs: the row's own ``agent``,
        else SWE_EVAL_AGENT for validation (negative group ids), else
        TMAX_AGENT (training, and non_training student tries)."""
        if sample.agent:
            return resolve_harness(sample.agent)
        return resolve_harness(
            self._eval_agent_name
            if group_id < 0 and not non_training
            else self._agent_name
        )

    async def _run_agent_rollout(
        self,
        *,
        adapter: AnthropicAdapter,
        generate_fn: GenerateFn,
        sample: TMaxSample,
        group_id: int,
        rollout_idx: int,
        sampling: "SamplingConfig",
        renderer: Renderer,
        non_training: bool = False,
        max_turns_override: int | None = None,
    ) -> tuple[Rollout, bool, int, str, _SandboxRolloutDiagnostics]:
        """Boot a sandbox, run the agent as root, grade the task in place.

        Always returns ``(Rollout, submitted, fmt_errors, finish_reason,
        sandbox_diagnostics)`` (errors caught + marked terminal) so one bad sibling
        never fails the whole group.
        ``submitted`` is whether the agent emitted the submit marker (False on any
        error / no-submit); ``fmt_errors`` is the tool-call parse-failure count;
        ``finish_reason`` is how the loop ended (submit / hit_max_turns /
        hit_time_budget / stopped_early, or "error" on the timeout/exception paths
        where the loop never returned). The caller aggregates these into the group's
        ``rollout/nonsubmit_frac``, ``rollout/format_*`` and ``rollout/finish_*``
        metrics.
        """
        rollout_id = RolloutTurnID(
            group_id=group_id, rollout_id=rollout_idx, turn_id=0
        ).to_string(include_turn=False)
        harness = self._harness_for(sample, group_id, non_training=non_training)
        agent_name = harness.name
        # Validation settings: negative ids, except non_training student tries,
        # which run with every training setting. Training-only side effects
        # (panes, reward shaping, signals) still key on group_id >= 0.
        is_eval = group_id < 0 and not non_training

        status = RolloutStatus.ERROR
        reward = 0.0
        error_msg = ""
        submitted = False
        baseline_digests: dict[str, str] | None = None
        net_baseline: dict[str, str] | None = None
        verifier_tree_start: str | None = None
        startup_start: dict[str, str] | None = None
        fmt_errors = 0  # total format errors this rollout (AgentRun.format_errors)
        # Per-category split (AgentRun.format_breakdown); empty when not tracked.
        format_breakdown: dict[str, int] = {}
        # Default for the timeout/exception paths where the harness never
        # returned (it sets its own reason on the normal path).
        finish_reason = "error"
        agent_turns = 0
        exec_trace: list[dict] = []
        pane_text: str | None = None
        infra_failed = False
        failure: dict = {}
        terminal_events: list[dict] = []
        failure_stage = "setup"
        # Disk-full events recorded before grading began (see the disk rule).
        disk_events_before_grade = 0
        # Per-test verifier breakdown; stays None unless the rollout was graded with
        # the CTRF read enabled and the task wrote a parsable report.
        ctrf: dict | None = None
        verifier: dict = {}
        # reward.txt's value, kept alongside a dense reward so both curves are
        # comparable on one run, and whether dense had to fall back to it.
        sparse_reward = 0.0
        dense_fallback = False
        # Verifier verdict for an unsubmitted rollout (shadow_grade_unsubmitted);
        # None when it did not run. Feeds the reward only under
        # grade_unsubmitted / eval_grade_unsubmitted.
        shadow_reward: float | None = None
        grade_unsubmitted = False
        issue_tracker = SandboxIssueTracker(
            SandboxLogContext(
                instance_id=sample.instance_id,
                group_id=group_id,
                rollout_id=rollout_idx,
            )
        )
        sandbox: Sandbox | None = None
        rollout_timeout = None
        # Hoisted out of the try so the completion line can report them whatever
        # path the rollout takes out of it. Both are pure reads of `sample`.
        budget_sec = self._agent_budget_sec(sample)
        verifier_sec = self._verifier_budget_sec(sample)
        if is_eval and self._eval_agent_budget_cap_sec > 0:
            budget_sec = min(budget_sec, self._eval_agent_budget_cap_sec)
        if is_eval and self._eval_verifier_budget_cap_sec > 0:
            verifier_sec = min(verifier_sec, self._eval_verifier_budget_cap_sec)
        # Validation groups carry negative ids.
        max_context_tokens = (
            self._eval_max_context_tokens if is_eval else self._max_context_tokens
        )
        # None keeps the harness default; -1 means no turn cap (time budget only).
        max_turns = None
        if is_eval and self._eval_max_turns:
            max_turns = _UNCAPPED_TURNS if self._eval_max_turns < 0 else self._eval_max_turns
        if max_turns_override is not None:
            max_turns = max_turns_override
        strict_opening = self._eval_strict_opening if is_eval else self._strict_opening
        violation_turn = 0
        started_at = time.monotonic()
        started_wall = time.time()
        # Sandbox exec wall-clock, filled by _RootSandbox as the agent runs;
        # hoisted here so the completion line can read it whatever path the
        # rollout takes out of the sandbox scope.
        exec_timing: dict = {"exec_secs": 0.0, "exec_n": 0}
        # Where this rollout's wall clock goes, by phase, because the phases have
        # different owners: the boot is the sandbox provider's, the agent loop is
        # the policy's -- split into commands actually run in the sandbox and time
        # waiting for the generator -- and grading is the task's. Without the
        # split, a rollout that spent its budget working cannot be told from one
        # that spent it queueing behind a saturated generator, and both land in
        # finish_reason=hit_time_budget.
        timing: dict = {}
        net_probe: dict = {}
        resource_probe: dict = {}
        # Where this rollout's record goes; None writes nothing (said once).
        run = _run_dir()
        collect_pane = (
            run is not None
            and group_id >= 0
            and os.environ.get("TMAX_PANE_DUMP", "0") == "1"
        )
        await self._rollout_gate.acquire_sibling(
            self._rollout_gate.sibling_priority(
                group_id, rollout_idx, non_training=non_training
            )
        )
        slot_at = time.monotonic()
        try:
            # open_session is inside the try so a failure still releases the slot.
            adapter.open_session(
                rollout_id,
                generate_fn=generate_fn,
                sampling=sampling,
                routing_session_id=rollout_id,
                max_context_tokens=max_context_tokens,
            )
            async with asyncio.timeout(
                self._guard_for(budget_sec, verifier_sec)
                + self._SANDBOX_BOOT_ALLOWANCE_SEC
            ) as rollout_timeout:
                # host_loop drives the sandbox with bash directly; it never runs the
                # Claude Code CLI, so skip the curl-based install (the tmax task
                # images have no curl, which would otherwise fail every boot).
                async with boot_agent_sandbox(
                    sample.image,
                    dockerfile=harness.boot_dockerfile(
                        sample.dockerfile,
                        sample.image,
                        network_blocked=harbor_env.blocks_network(
                            getattr(sample, "boot_kwargs", {})
                        ),
                    ),
                    build_context=sample.build_context,
                    install_claude=False,
                    cpu=sample.daytona_cpu,
                    memory=harness.boot_mem_gb(sample.daytona_mem_gb),
                    disk_gb=sample.daytona_disk_gb,
                    issue_tracker=issue_tracker,
                    failure_diagnostics_dir=(
                        run.daytona_diagnostics(
                            sample.instance_id, group_id, rollout_idx
                        )
                        if run is not None
                        else None
                    ),
                    labels={
                        "task": sample.instance_id,
                        "group": str(group_id),
                        "rollout": str(rollout_idx),
                        **({"run": run.name} if run is not None else {}),
                    },
                    # A TB4 row's GPU/region or compose project; empty otherwise
                    # (and absent on a sample unpickled from an older checkpoint).
                    **getattr(sample, "boot_kwargs", {}),
                ) as sandbox:
                    # Sandbox is up: shrink the guard back to the agent's own
                    # envelope. Boot-queue time must not eat the agent's budget --
                    # the deadline restarts here, exactly like the agent's own
                    # deadline (set at agent start in the harness).
                    timing["boot_secs"] = time.monotonic() - slot_at
                    # Force every tool command to run as root (tmax tasks touch
                    # system paths); an in-process harness dispatches its commands here.
                    root_sb = _RootSandbox(sandbox, exec_timing)
                    net_probe = await _net_probe(sandbox)
                    boot_resources = await _resource_probe(sandbox)
                    if boot_resources:
                        resource_probe["boot"] = boot_resources
                    if net_probe:
                        logger.info(
                            "[tmax_net_probe] %s",
                            json.dumps(
                                {
                                    "event": "tmax_net_probe",
                                    "instance_id": sample.instance_id,
                                    "group_id": group_id,
                                    "rollout_id": rollout_idx,
                                    "sandbox_id": sandbox.sandbox_id,
                                    **net_probe,
                                },
                                sort_keys=True,
                            ),
                        )
                    rollout_timeout.reschedule(
                        asyncio.get_running_loop().time()
                        + self._guard_for(budget_sec, verifier_sec)
                    )
                    # Docker would have run this as PID 1 before anything else; our
                    # backends exec commands directly, so start it here or every
                    # task that depends on it is unsolvable.
                    if sample.entrypoint:
                        await _start_entrypoint(
                            root_sb, sample.entrypoint, workdir=sample.workdir
                        )
                    # Seed the agent-facing inputs (environment/seeds/* -> /workspace)
                    # BEFORE the agent runs -- upstream seeds at reset. Without this,
                    # seed-bearing tasks are unsolvable (inputs absent during rollout).
                    # Grading fixtures (tests/*) are uploaded later by grade_tmax.
                    await seed_workspace(root_sb, sample.tmax)
                    if _NONINTERACTIVE_DEBCONF:
                        await _set_debconf_noninteractive(root_sb)
                    healthcheck = getattr(sample, "healthcheck", None)
                    if healthcheck:
                        # Harbor waits for [environment].healthcheck before the
                        # agent starts (TB4 kv-live-surgery). Its wait is setup,
                        # not the agent's time: restart the guard after it.
                        await harbor_env.run_healthcheck(root_sb, healthcheck)
                        rollout_timeout.reschedule(
                            asyncio.get_running_loop().time()
                            + self._guard_for(budget_sec, verifier_sec)
                        )
                    # INTEGRITY BASELINE: digest the row's protected paths NOW -- after setup,
                    # before the agent's first action -- and keep the digests harness-side for grade_tmax
                    # to re-measure. A row without protected paths gets None and grades exactly as before.
                    # A failure here is the harness's, not the policy's: it raises and voids the episode.
                    baseline_digests = await capture_baseline(
                        root_sb,
                        sample.tmax,
                        workdir=sample.workdir,
                        timeout=verifier_sec or 120,
                    )
                    # Same moment: a baked row's verifier tree hash (TMAX_VERIFIER_TREE_CHECK)
                    # and the Python startup files (TMAX_VERIFIER_STARTUP_QUARANTINE).
                    verifier_tree_start, startup_start = await capture_start_state(
                        root_sb, sample.tmax
                    )
                    # The network config as setup left it: a verifier that later
                    # fails on the network is unscored only if the agent did not
                    # change it (grading.verifier_net_guard). A separate verifier
                    # boots fresh and needs none.
                    if _VERIFIER_NET_GUARD and not sample.tmax.get("separate_verifier"):
                        net_baseline = await capture_net_state(
                            root_sb, workdir=sample.workdir
                        )
                    # An image without tmux is a finding only for a harness
                    # that drives tmux.
                    if harness.drives_tmux:
                        try:
                            _rc, _o, _e = await root_sb.exec(
                                "command -v tmux >/dev/null 2>&1", check=False
                            )
                            if _rc != 0:
                                _note_image_without_tmux(
                                    sample, group_id=group_id, rollout_idx=rollout_idx
                                )
                        except Exception:  # noqa: BLE001 -- never fail a rollout on this
                            pass
                    # A TB4 image that declares its own user: the agent runs as
                    # that user, the harness (root_sb) stays root, as in Harbor.
                    agent_user = getattr(sample, "agent_user", "")
                    agent_sb = (
                        _RootSandbox(
                            await harbor_env.enter_as_agent_user(sandbox, agent_user),
                            exec_timing,
                        )
                        if agent_user
                        else root_sb
                    )
                    failure_stage = "agent"
                    if harness.serves_http:
                        await self._serve_adapter(adapter)
                    agent_at = time.monotonic()
                    exec_before_agent = exec_timing["exec_secs"]
                    try:
                        agent_run = await get_agent(agent_name)(
                            AgentTask(
                                sandbox=agent_sb,
                                instruction=sample.problem_statement,
                                session_id=rollout_id,
                                adapter=adapter,
                                time_budget_sec=budget_sec,
                                workdir=sample.workdir,
                                max_context_tokens=max_context_tokens,
                                max_turns=max_turns,
                                strict_opening=strict_opening,
                                context_notice=not is_eval
                                or self._eval_context_notice,
                                format_streak_limit=(
                                    self._format_streak_limit if not is_eval else 0
                                ),
                            )
                        )
                    except Exception as e:
                        # The sandbox goes away with this block: read its memory
                        # now, for _memory_death_evidence, if it may have died.
                        if (
                            _SCORE_AGENT_STAGE_FAILURES
                            and not is_eval
                            and _agent_stage_platform_reason(
                                f"{type(e).__name__}: {e}"
                            )
                            in _DEATH_MASK_REASONS
                        ):
                            resource_probe["agent_failure"] = (
                                await _late_resource_probe(sandbox)
                            )
                        raise
                    timing["agent_secs"] = time.monotonic() - agent_at
                    timing["agent_exec_secs"] = (
                        exec_timing["exec_secs"] - exec_before_agent
                    )
                    # None = the harness has no submit signal at all; grade anyway
                    # (see AgentRun.submitted) and report it as submitted for the
                    # trace, since a graded rollout is what the reward reflects.
                    submitted = agent_run.submitted is not False
                    fmt_errors = agent_run.format_errors
                    format_breakdown = dict(agent_run.format_breakdown)
                    finish_reason = agent_run.finish_reason
                    violation_turn = agent_run.violation_turn
                    # The harness's own turn count, which is what decides
                    # finish_reason (a harness reports hit_max_turns off ITS counter).
                    # Reports otherwise show len(rollout.turns) -- the trainable turns
                    # left after empty completions are dropped -- so a trajectory that
                    # spun out its turn budget on empty replies reads as a short one.
                    agent_turns = agent_run.turns
                    exec_trace = agent_run.exec_trace
                    terminal_events = agent_run.terminal_events
                    if not submitted:
                        failure = {"origin": "agent", "reason": finish_reason}
                    if collect_pane and agent_run.pane_path:
                        # The transcript lives in the sandbox, which goes away
                        # with this block; its loss must not fail a graded rollout.
                        try:
                            pane_text = (
                                await root_sb.read_file(agent_run.pane_path) or ""
                            )
                        except Exception as e:  # noqa: BLE001
                            logger.warning(
                                f"[tmax] {rollout_id}: could not collect "
                                f"{agent_run.pane_path}: {type(e).__name__}: {e}"
                            )
                    # tmax runs the verifier only on the submit marker; a rollout that
                    # never submits scores 0 (matches SWERLVanilluxSandboxEnv). No
                    # git_diff: grade the agent's OWN sandbox in place. ``None`` means
                    # the harness has no submit signal -- grade anyway rather than
                    # scoring every rollout 0 (see AgentRun.submitted).
                    # grade_unsubmitted / eval_grade_unsubmitted: grade it anyway
                    # and score the verdict, as Harbor does.
                    grade_unsubmitted = (
                        not submitted
                        and finish_reason not in _RULE_TERMINATED_REASONS
                        and (
                            self._eval_grade_unsubmitted
                            if is_eval
                            else self._grade_unsubmitted
                        )
                    )
                    if submitted or grade_unsubmitted:
                        failure_stage = "verifier"
                        disk_events_before_grade = _disk_events(issue_tracker)
                        grade_at = time.monotonic()
                        separate = sample.tmax.get("separate_verifier")
                        if separate:
                            # The verifier sandbox boots now, on the agent's
                            # clock: give it the same boot allowance the agent's
                            # sandbox had.
                            # Collecting the artifacts (collect hooks, stopping
                            # main, per-artifact copies) and restoring them come
                            # on top, which the guard's fixed slack does not cover.
                            rollout_timeout.reschedule(
                                rollout_timeout.when()
                                + self._SANDBOX_BOOT_ALLOWANCE_SEC
                                + separate_collect_budget_sec(separate)
                            )
                            reward, ctrf = await self._grade_separate(
                                sandbox,
                                sample,
                                verifier_sec=verifier_sec,
                                diagnostics=verifier,
                                rollout_id=rollout_id,
                                labels={
                                    "task": sample.instance_id,
                                    "group": str(group_id),
                                    "rollout": str(rollout_idx),
                                    "role": "verifier",
                                    **({"run": run.name} if run is not None else {}),
                                },
                            )
                        else:
                            reward = await grade_tmax(
                                sandbox,
                                sample.tmax,
                                workdir=sample.workdir,
                                timeout_sec=verifier_sec,
                                baseline_digests=baseline_digests,
                                net_baseline=net_baseline,
                                verifier_tree_start=verifier_tree_start,
                                startup_start=startup_start,
                                diagnostics=verifier,
                            )
                            ctrf = await self._read_ctrf_quietly(sandbox, rollout_id)
                        timing["grade_secs"] = time.monotonic() - grade_at
                        sparse_reward = reward
                        if grade_unsubmitted:
                            shadow_reward = reward
                            verifier["graded_unsubmitted"] = True
                        # Training only. Validation groups carry negative ids (see
                        # Controller) and MUST stay on the binary verdict: TB2.1
                        # avg@k / pass@k are defined on all-tests-pass, so a dense
                        # validation reward would silently stop being a solve rate
                        # and stop being comparable to the published numbers.
                        if self._reward_mode == "dense" and not is_eval:
                            dense = ctrf_pass_fraction(ctrf)
                            dense_fallback = dense is None
                            reward = sparse_reward if dense is None else dense
                    else:
                        reward = 0.0
                        # A strict-rule ending is not a "did it solve it anyway"
                        # question, so it costs no verifier run.
                        if (
                            self._shadow_grade_unsubmitted
                            and not sample.tmax.get("separate_verifier")
                            and finish_reason not in _RULE_TERMINATED_REASONS
                            and (
                                not is_eval
                                or self._eval_shadow_grade_timeouts
                                or finish_reason != "hit_time_budget"
                            )
                        ):
                            # Grade the sandbox as the agent left it, for the
                            # record only; the rollout keeps reward 0. A failed
                            # shadow run must not turn a scored rollout into an
                            # infra failure, so its errors stay here.
                            shadow: dict = {}
                            grade_at = time.monotonic()
                            try:
                                shadow_reward = await grade_tmax(
                                    sandbox,
                                    sample.tmax,
                                    workdir=sample.workdir,
                                    timeout_sec=verifier_sec,
                                    baseline_digests=baseline_digests,
                                    net_baseline=net_baseline,
                                    verifier_tree_start=verifier_tree_start,
                                    startup_start=startup_start,
                                    diagnostics=shadow,
                                )
                            except Exception as e:  # noqa: BLE001
                                logger.warning(
                                    f"[tmax] {rollout_id}: shadow grade failed "
                                    f"({type(e).__name__}: {e})"
                                )
                            timing["shadow_grade_secs"] = time.monotonic() - grade_at
                            verifier["shadow"] = {"reward": shadow_reward, **shadow}
                    if resource_probe:
                        resource_probe["end"] = await _resource_probe(sandbox)
                        logger.info(
                            "[tmax_resource_probe] %s",
                            json.dumps(
                                {
                                    "event": "tmax_resource_probe",
                                    "instance_id": sample.instance_id,
                                    "group_id": group_id,
                                    "rollout_id": rollout_idx,
                                    "finish_reason": finish_reason,
                                    "declared": {
                                        "cpu": sample.daytona_cpu,
                                        "mem_gb": sample.daytona_mem_gb,
                                        "disk_gb": sample.daytona_disk_gb,
                                    },
                                    **resource_probe,
                                },
                                sort_keys=True,
                            ),
                        )
                status = RolloutStatus.COMPLETED
        except (TimeoutError, asyncio.TimeoutError):
            infra_failed = True
            reward = 0.0
            status = RolloutStatus.ERROR_TIMEOUT
            if rollout_timeout is not None and rollout_timeout.expired():
                logger.warning("[tmax] %s: wall-clock guard fired", rollout_id)
                error_msg = "wall_clock_timeout"
            else:
                logger.exception("[tmax] %s: sandbox timeout", rollout_id)
                error_msg = "sandbox_timeout"
            failure = {"origin": "unknown", "reason": error_msg, "stage": failure_stage}
        except Exception as e:
            reward = 0.0
            error_msg = f"{type(e).__name__}: {e}"
            terminal_events = getattr(e, "terminal_events", terminal_events)
            keep_mask = getattr(e, "failure_reason", None) in _MASKED_AGENT_FAILURES
            if (
                failure_stage == "agent"
                and _disk_events(issue_tracker)
                and not keep_mask
            ) or (
                # Full before the verifier script ran (`mkdir /tests: no space
                # left on device` at upload): what filled it is the agent's.
                failure_stage == "verifier"
                and _disk_events(issue_tracker) > disk_events_before_grade
                and "exit_code" not in verifier
                and not sample.tmax.get("separate_verifier")
                # Unless it had the disk threshold free before grading.
                and not harness_disk_fault(verifier)
            ):
                # The sandbox's own quota filled while the agent was driving it,
                # and the harness then lost the sandbox (a session or command
                # needs a directory it cannot create). Every row in a mix was
                # oracle-validated at or under its declared disk, so the fill is
                # the agent's doing -- an unguarded recursive CTE, a torch install
                # the task never needed -- and it is scored 0 like any other
                # failed attempt.
                # Left as infra_failed it is dropped from the batch instead, and
                # the policy is never penalised for exhausting its disk.
                infra_failed = False
                status = RolloutStatus.COMPLETED
                finish_reason = "disk_exhausted"
                logger.warning(
                    "[tmax] %s: disk exhausted by the agent, scored 0 (%s)",
                    rollout_id,
                    error_msg,
                )
                failure = {
                    "origin": "agent",
                    "reason": "disk_exhausted",
                    "stage": failure_stage,
                }
            else:
                infra_failed = True
                logger.exception("[tmax] %s: rollout failed", rollout_id)
                status = RolloutStatus.ERROR
                # infra_failed remains the compatibility flag for an unscored
                # attempt. A transport/terminal exception alone establishes no
                # blame.
                failure = {
                    "origin": "unknown",
                    "reason": getattr(e, "failure_reason", type(e).__name__),
                    "stage": failure_stage,
                }
                if (
                    failure_stage == "verifier"
                    and _disk_events(issue_tracker) > disk_events_before_grade
                    and harness_disk_fault(verifier)
                ):
                    # The sandbox died of a full disk during grading after
                    # the free-space reading cleared the threshold.
                    failure["reason"] = "verifier_disk"
                if failure_stage == "setup":
                    # The build error, for the revert signal.
                    failure["error"] = error_msg[-_BUILD_ERROR_TAIL:]
        finally:
            self._rollout_gate.release()
            captured = await adapter.finish_session(rollout_id)

        # The sandbox died during the agent's run and its last turn ran a command
        # that kills it: the agent's outcome, scored 0 and trained on, not masked.
        # Timeouts keep the mask, as do failures with no completed turn.
        if (
            _SCORE_SELF_DESTRUCT
            and infra_failed
            and status == RolloutStatus.ERROR
            and failure_stage == "agent"
            and failure.get("reason") not in _MASKED_AGENT_FAILURES
            and captured
            and captured[-1].completion_token_ids
        ):
            matched = match_self_destruct(
                last_turn_commands(captured),
                episode_commands=last_turn_commands(captured, len(captured)),
                error=error_msg,
                terminal_events=terminal_events,
            )
            if matched is not None:
                infra_failed = False
                status = RolloutStatus.COMPLETED
                finish_reason = "sandbox_destroyed"
                logger.warning(
                    f"[tmax] {rollout_id}: sandbox destroyed by the agent's "
                    f"last command, scored 0 ({matched!r}; {error_msg})"
                )
                failure = {
                    "origin": "agent",
                    "reason": "sandbox_destroyed",
                    "stage": failure_stage,
                    "matched": matched,
                }

        if (
            _SCORE_AGENT_STAGE_FAILURES
            and not is_eval
            and infra_failed
            and status == RolloutStatus.ERROR
            and failure_stage == "agent"
            and failure.get("reason") not in _MASKED_AGENT_FAILURES
            and captured
            and captured[-1].completion_token_ids
        ):
            platform_reason = _agent_stage_platform_reason(error_msg or "")
            memory_evidence = heavy_command = None
            if platform_reason in _DEATH_MASK_REASONS:
                memory_evidence = _memory_death_evidence(resource_probe, captured)
                if memory_evidence is None:
                    heavy_command = _heavy_last_command(captured)
            if (
                platform_reason is None
                or memory_evidence is not None
                or heavy_command is not None
            ):
                infra_failed = False
                status = RolloutStatus.COMPLETED
                finish_reason = "sandbox_failed"
                logger.warning(
                    f"[tmax] {rollout_id}: sandbox failed during the agent's run, "
                    f"scored 0 ({error_msg})"
                    + (f" [memory: {memory_evidence}]" if memory_evidence else "")
                    + (f" [last command: {heavy_command!r}]" if heavy_command else "")
                )
                failure = {
                    "origin": "agent",
                    "reason": "sandbox_failed",
                    "stage": failure_stage,
                    "error": (error_msg or "")[:200],
                }
                if memory_evidence is not None:
                    failure["memory_evidence"] = memory_evidence
                if heavy_command is not None:
                    failure["heavy_command"] = heavy_command
            else:
                # Stable tag for reports: one line per masked rollout.
                logger.warning(
                    f"[platform_mask] reason={platform_reason} "
                    f"rollout={rollout_id} task={sample.instance_id} "
                    f"error={(error_msg or '')[:200]!r}"
                )
                failure["platform_mask"] = platform_reason

        disk_gb = (
            sandbox.allocated_disk_gb
            if sandbox is not None
            else sample.daytona_disk_gb
            or int(os.environ.get("TT_DAYTONA_DISK_GB", "6"))
        )
        diagnostics = _SandboxRolloutDiagnostics(
            sandbox_id=sandbox.sandbox_id if sandbox is not None else "",
            disk_gb=disk_gb,
            issue_counts=issue_tracker.counts,
            issues=issue_tracker.issues,
            num_dropped_details=issue_tracker.num_dropped_details,
            infra_failed=infra_failed,
            failure=failure,
            terminal_events=terminal_events,
            timing=dict(timing),
            net_probe=dict(net_probe),
            resource_probe=dict(resource_probe),
        )

        turns = _captured_to_turns(captured, group_id, rollout_idx)
        if grade_unsubmitted and group_id >= 0 and finish_reason == "hit_context_limit":
            _drop_context_wall_turn(turns, captured)

        # Load-bearing invariant: the off-policy age filter (controller) takes
        # min()/max() over each sample's turn policy versions, which TypeErrors
        # on None. Over-budget/empty turns carry version None and are dropped
        # above; assert none leaked so a violation fails here (clear) instead of
        # deep in the batcher.
        assert all(
            t.min_policy_version is not None and t.max_policy_version is not None
            for t in turns
        ), (
            f"{rollout_id}: a trainable RolloutTurn has a None policy version "
            "(empty-turn drop invariant broke)"
        )

        if not turns:
            status = RolloutStatus.ERROR
            if not error_msg:
                n_cap = len(captured)
                n_empty = sum(1 for ct in captured if not ct.completion_token_ids)
                error_msg = (
                    f"no_trainable_turns: captured={n_cap} empty_completions={n_empty}"
                )
        else:
            # Wrong-submit penalty (SWE_WRONG_SUBMIT_PENALTY, default 0 = off).
            # The unshaped reward gives +1 for a correct submit and 0 for BOTH a
            # wrong submit and a timeout, so submitting costs nothing and the
            # policy drifts toward eager submission, trading submit precision
            # for submit rate. A negative reward for a graded-wrong submit makes the
            # within-group ordering correct-submit > keep-working > wrong-submit,
            # which is the missing gradient toward "explore until sure".
            shaped = float(reward)
            _pen = float(os.environ.get("SWE_WRONG_SUBMIT_PENALTY", "0") or "0")
            if _pen > 0 and submitted and shaped <= 0.0:
                shaped = -_pen
            turns[-1].env_rewards = {TMAX_REWARD_KEY: shaped}

        # `or not turns`: a rollout that never took a turn is the one case where
        # the task is named nowhere else. The sandbox created fine, so there are no
        # issue_counts to trip this, and the per-rollout `[tmax] group=N/rollout=M`
        # line carries no instance_id -- so a task that kills every rollout in its
        # group leaves no record of which task it was, and an all-error group is
        # dropped before it can even emit an evolution signal (NaN rewards are not
        # scored).
        if diagnostics.issue_counts or not turns:
            logger.warning(
                "[tmax_sandbox_summary] %s",
                json.dumps(
                    {
                        "event": "tmax_sandbox_summary",
                        "instance_id": sample.instance_id,
                        "group_id": group_id,
                        "rollout_id": rollout_idx,
                        "sandbox_id": diagnostics.sandbox_id,
                        "image": sample.image,
                        "disk_gb": diagnostics.disk_gb,
                        "status": str(status),
                        "submitted": submitted,
                        "reward": reward,
                        "finish_reason": finish_reason,
                        "infra_failed": diagnostics.infra_failed,
                        "failure": diagnostics.failure,
                        "issue_counts": diagnostics.issue_counts,
                        "num_dropped_details": diagnostics.num_dropped_details,
                        "net_probe": diagnostics.net_probe,
                        "resource_probe": diagnostics.resource_probe,
                    },
                    sort_keys=True,
                ),
            )

        # Suspected out-of-memory kills, surfaced as a greppable per-rollout
        # flag: exit 137 / oom phrasing in any env message. The default sandbox
        # can be smaller than a task's declared req_memory_mb, so this is the
        # readout that says when memory, not the model, failed the task.
        _oom_marks = (
            "Killed",
            "Out of memory",
            "Cannot allocate memory",
            "MemoryError",
            "exit=137",
            "exit code 137",
            "No space left on device",
            "Disk quota exceeded",
        )
        oom_suspect = any(
            any(m in self._message_text(msg) for m in _oom_marks)
            for turn in turns
            for msg in turn.env_messages
        )
        # secs/budget are what tells a budget change apart from a no-op. Nothing
        # else records how long a rollout ran: the trace dump carries turns but no
        # clock, and only the rollout that overruns its guard leaves a mark
        # (error_timeout, rare). Without
        # these two numbers, "how many rollouts run long enough for the budget to
        # matter" is unanswerable, and the budget gets picked by feel.
        logger.info(
            "[tmax] %s: status=%s reward=%.2f turns=%d oom_suspect=%d "
            "secs=%.0f exec_secs=%.0f exec_n=%d budget=%d%s",
            rollout_id,
            status,
            reward,
            len(turns),
            int(oom_suspect),
            time.monotonic() - started_at,
            exec_timing["exec_secs"],
            exec_timing["exec_n"],
            budget_sec,
            "" if shadow_reward is None else f" shadow_reward={shadow_reward:.2f}",
        )
        record = None
        if run is not None:
            _t_record = time.perf_counter()
            record = _write_rollout_record(
                run,
                defer_write=_RECORD_WRITE_OFF_LOOP,
                sample=sample,
                group_id=group_id,
                rollout_idx=rollout_idx,
                captured=captured,
                renderer=renderer,
                status=str(status),
                reward=reward,
                submitted=submitted,
                fmt_errors=fmt_errors,
                error_msg=error_msg,
                finish_reason=finish_reason,
                sandbox_diagnostics=diagnostics,
                exec_trace=exec_trace,
                secs=time.monotonic() - started_at,
                budget_sec=budget_sec,
                agent=agent_name,
                started=layout.stamp(started_wall),
                verifier=verifier,
                ctrf=ctrf,
                format_breakdown=format_breakdown,
                **({"student_try": True} if non_training else {}),
            )
            if _RECORD_WRITE_OFF_LOOP and record is not None:
                # Built on the loop (the tokenizer stays on one thread); the
                # file write, seconds on a network mount, goes to a worker so
                # it does not stall every other agent's turn.
                _profile.add("rollout_record_build", time.perf_counter() - _t_record)
                record, write = record
                _t_io = time.perf_counter()
                try:
                    await asyncio.to_thread(write)
                except Exception as e:  # noqa: BLE001 -- as in _write_rollout_record
                    logger.warning(f"[tmax] rollout record failed for {record}: {e}")
                    record = None
                _profile.add("rollout_record_io", time.perf_counter() - _t_io)
            _profile.add("rollout_record_write", time.perf_counter() - _t_record)
            if pane_text is not None:
                _write_pane(run, sample, group_id, rollout_idx, pane_text)
        return (
            Rollout(
                group_id=group_id,
                rollout_id=rollout_idx,
                status=status,
                turns=turns,
                # Keep the per-rollout loop outcome: the group metrics average these
                # away, but a trace report needs to say why THIS rollout stopped
                # (e.g. a turn truncated inside <think> that never emitted a
                # tool_call is a format_errors=1 / stopped_early rollout).
                diagnostics={
                    "sampling_seed": sampling.seed,
                    "finish_reason": finish_reason,
                    "violation_turn": violation_turn,
                    "agent_turns": agent_turns,
                    "agent": agent_name,
                    "format_errors": fmt_errors,
                    "format_breakdown": format_breakdown,
                    "submitted": submitted,
                    "infra_failed": diagnostics.infra_failed,
                    "failure": diagnostics.failure,
                    "terminal_events": diagnostics.terminal_events,
                    "ctrf": ctrf,
                    "verifier": verifier,
                    "sparse_reward": sparse_reward,
                    "dense_fallback": dense_fallback,
                    "shadow_reward": shadow_reward,
                    # Relative to the run directory, so the group-level signal
                    # can list its siblings' records; None when none was written.
                    "record": record,
                    **(
                        {"secs": round(time.monotonic() - started_at, 1)}
                        if non_training
                        else {}
                    ),
                },
            ),
            submitted,
            fmt_errors,
            finish_reason,
            diagnostics,
        )
