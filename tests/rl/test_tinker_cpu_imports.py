# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU-only import isolation, recipe parity, and smoke dry-run tests for backbone/tinker."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CORE = REPO / "backbone" / "torchtitan" / "core"

GPU_WHEELS = ("vllm", "monarch", "torchstore")
FORBIDDEN_TINKER_IMPORTS = (
    "vllm",
    "monarch",
    "torchstore",
    "backbone.torchtitan.tmax.config_registry",
    "backbone.torchtitan.rl.controller",
)
TINKER_MODULES = (
    "backbone.tinker.recipe",
    "backbone.tinker.loss",
    "backbone.tinker.generate",
    "backbone.tinker.billing",
    "backbone.tinker.check_env",
    "backbone.tinker.train",
    "backbone.tinker.smoke_alphabet_sort",
)


@pytest.fixture
def clean_recipe_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear ambient SWE_* / TMAX_* env vars so recipe tests start from defaults."""
    for key in list(os.environ):
        if key.startswith(("SWE_", "TMAX_")):
            monkeypatch.delenv(key, raising=False)


def _run_blocked_import_probe(modules: tuple[str, ...]) -> dict:
    """Import ``modules`` in a fresh Python process with GPU wheels actively blocked."""
    code = textwrap.dedent(
        f"""
        import importlib, json, sys

        BLOCKED = set({list(GPU_WHEELS)!r})

        class _BlockGPUWheels:
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".")[0] in BLOCKED:
                    raise ImportError(f"blocked GPU wheel: {{fullname}}")
                return None

        sys.meta_path.insert(0, _BlockGPUWheels())

        imported, skipped, errors = [], {{}}, {{}}
        ours = ("backbone", "harness", "tmax", "torchtitan")
        for mod in {list(modules)!r}:
            try:
                importlib.import_module(mod)
                imported.append(mod)
            except ModuleNotFoundError as exc:
                missing = (exc.name or "").split(".")[0]
                if missing in BLOCKED or missing in ours:
                    errors[mod] = repr(exc)
                else:
                    skipped[mod] = missing
            except Exception as exc:
                errors[mod] = repr(exc)

        print(json.dumps({{
            "imported": imported,
            "skipped": skipped,
            "errors": errors,
            "loaded": sorted(sys.modules),
        }}))
        """
    )
    env = dict(os.environ)
    inherited = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(CORE), *inherited])
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        cwd=REPO,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_tinker_modules_import_without_gpu_wheels() -> None:
    """Every backbone.tinker module must import with vllm/monarch/torchstore blocked."""
    report = _run_blocked_import_probe(TINKER_MODULES)
    assert report["errors"] == {}, f"Unexpected import errors: {report['errors']}"

    loaded = set(report["loaded"])
    for forbidden in FORBIDDEN_TINKER_IMPORTS:
        matches = [m for m in loaded if m == forbidden or m.startswith(f"{forbidden}.")]
        assert matches == [], f"Forbidden module(s) loaded: {matches}"

    # Pure-stdlib/torch modules must always import even in minimal CPU CI.
    for always_importable in (
        "backbone.tinker.billing",
        "backbone.tinker.check_env",
        "backbone.tinker.train",
    ):
        assert always_importable in report["imported"]

    # When the [tinker] optional deps are installed, all 7 modules must import cleanly.
    if all(
        importlib.util.find_spec(pkg) is not None
        for pkg in ("tinker", "renderers", "aiohttp", "datasets", "torch", "tensorboard")
    ):
        assert report["skipped"] == {}
        assert set(report["imported"]) == set(TINKER_MODULES)


def _import_recipe():
    pytest.importorskip("torch")
    pytest.importorskip("renderers")
    pytest.importorskip("aiohttp")
    pytest.importorskip("tensorboard")
    from backbone.tinker import recipe

    return recipe


def test_recipe_defaults_match_tmax_9b_spec(clean_recipe_env: None) -> None:
    """Default values of build_tmax_9b_tinker_recipe() match rl_grpo_qwen3_5_9b_tmax()."""
    recipe = _import_recipe()
    from backbone.tinker.train import _adam, _check_recipe

    cfg = recipe.build_tmax_9b_tinker_recipe()

    # Renderer
    assert cfg.renderer.name == "qwen3_5"
    assert cfg.renderer.thinking_retention == "all"

    # Rollouter + datasets
    assert cfg.rollouter.train_dataset.seed == 42
    assert cfg.rollouter.train_dataset.shuffle is True
    assert cfg.rollouter.train_dataset.reshuffle_each_epoch is True
    assert cfg.rollouter.train_dataset.holdout_n == 0
    assert cfg.rollouter.train_dataset.split == "train"
    assert cfg.rollouter.validation_dataset.seed == 99
    assert cfg.rollouter.validation_dataset.shuffle is False
    assert cfg.rollouter.validation_dataset.holdout_n == 0
    assert cfg.rollouter.advantage.should_std_normalize is False
    assert cfg.rollouter.rollout_concurrency == 16
    assert cfg.rollouter.time_budget_sec == 1900
    assert cfg.rollouter.eval_timeout_sec == 600
    assert cfg.rollouter.max_context_tokens == 65536 - 2048
    assert cfg.rollouter.strict_opening is True
    assert cfg.rollouter.format_streak_limit == 5
    assert cfg.rollouter.eval_strict_opening is False
    assert cfg.rollouter.evolution_harder_ratio == 1.0
    assert cfg.rollouter.evolution_easier_ratio == 0.0
    assert cfg.rollouter.evolution_min_scored == 2
    assert cfg.rollouter.reward_mode == "sparse"
    assert cfg.rollouter.shadow_grade_unsubmitted is True
    assert cfg.rollouter.grade_unsubmitted is False
    assert cfg.rollouter.eval_grade_unsubmitted is True

    # Async loop + builder + batcher
    ab = cfg.async_loop
    assert ab.num_training_steps == 100
    assert ab.num_groups_per_train_step == 8
    assert ab.group_size == 32
    assert ab.max_offpolicy_steps == 4
    assert ab.max_active_rollout_groups == 40
    assert ab.resolved_max_active_rollout_groups() == 40
    assert ab.resolved_initial_active_rollout_groups() == 32
    assert ab.training_sample_builder.drop_zero_std_reward_groups is True
    assert ab.training_sample_builder.drop_groups_with_untrainable_rollouts is False
    assert ab.batcher.batch.seq_len == 65536
    assert ab.batcher.batch.local_batch_size == 1
    assert ab.batcher.skip_zero_advantage_samples is False
    assert ab.batcher.zero_advantage_tokens_in_loss_denominator is True
    assert ab.batcher.loss_aggregation == "prompt_mean"
    assert ab.batcher.packing == "first_fit_decreasing"

    # Sampling + trainer loss + AdamW
    assert cfg.generator.sampling.temperature == 1.0
    assert cfg.generator.sampling.top_p == 1.0
    assert cfg.generator.sampling.max_tokens == 16384
    assert cfg.generator.sampling.num_topk_logprobs == 0
    assert cfg.generator.debug.seed is None
    assert cfg.trainer.loss.num_chunks == 32
    assert type(cfg.trainer.loss.loss_fn).__qualname__ == "DPPOLoss.Config"
    assert cfg.trainer.loss.loss_fn.divergence_threshold == 0.1
    assert cfg.trainer.loss.loss_fn.divergence_type == "tv"
    assert cfg.trainer.loss.loss_fn.ratio_cap == 0.0
    assert cfg.trainer.training.max_norm == 1.0
    assert cfg.trainer.training.dtype == "float32"
    assert cfg.trainer.training.mixed_precision_param == "bfloat16"
    assert cfg.trainer.training.mixed_precision_reduce == "float32"

    # Convenience accessors & train.py helpers
    assert cfg.sampling is cfg.generator.sampling
    assert cfg.batcher is cfg.async_loop.batcher
    assert cfg.training_sample_builder is cfg.async_loop.training_sample_builder
    assert cfg.loss is cfg.trainer.loss
    assert cfg.grad_clip_norm == 1.0

    checked = _check_recipe(cfg, cfg.rollouter.max_context_tokens, 65536)
    assert checked["loss"] == "DPPOLoss.Config"
    assert checked["divergence_threshold"] == 0.1
    assert checked["divergence_type"] == "tv"
    assert checked["loss_aggregation"] == "prompt_mean"
    assert checked["group_size"] == 32
    assert checked["num_groups_per_train_step"] == 8
    assert checked["max_offpolicy_steps"] == 4
    assert checked["max_active_rollout_groups"] == 40
    assert checked["initial_active_rollout_groups"] == 32
    assert checked["agent_context_cap"] == 63488

    adam = _adam(cfg, 1.5e-5)
    assert adam == {
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
        "learning_rate": 1.5e-5,
    }


def test_recipe_env_overrides(
    clean_recipe_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All key SWE_* and TMAX_* overrides match config_registry semantics."""
    recipe = _import_recipe()
    from backbone.tinker.train import _check_recipe

    # Mirrors backbone/tinker/smoke.env + additional overrides.
    env = {
        "SWE_PROMPT_DATA": "/tmp/live.jsonl",
        "SWE_INCLUDE_PROMPTS": "/tmp/ids.txt",
        "SWE_SKIP_PROMPTS": "/tmp/skip.txt",
        "SWE_GROUP_SIZE": "12",
        "SWE_NUM_GROUPS_PER_TRAIN_STEP": "32",
        "SWE_OFFPOLICY_STEPS": "5",
        "SWE_INITIAL_ACTIVE_GROUPS": "64",
        "SWE_MAX_ACTIVE_GROUPS": "160",
        "SWE_ROLLOUT_CONCURRENCY": "1904",
        "SWE_NUM_ROLLOUT_WORKERS": "16",
        "SWE_DROP_ZERO_STD": "0",
        "SWE_LOSS_EXCLUDE_ZERO_ADV": "1",
        "SWE_LOSS_AGG": "token_mean",
        "SWE_PACKING": "next_fit",
        "SWE_LOCAL_BSZ": "2",
        "SWE_TMAX_CONTEXT": "32768",
        "TMAX_TURN_MAX_TOKENS": "8192",
        "SWE_TIME_BUDGET_SEC": "2400",
        "TMAX_EVAL_TIMEOUT_SEC": "900",
        "SWE_STRICT_OPENING": "0",
        "TMAX_FORMAT_STREAK_LIMIT": "3",
        "SWE_REWARD_DENSE": "1",
        "TMAX_GRADE_UNSUBMITTED_TRAIN": "1",
        "TMAX_SHADOW_GRADE_UNSUBMITTED": "0",
        "SWE_EVOLUTION_HARDER_RATIO": "0.75",
        "SWE_EVOLUTION_EASIER_RATIO": "0.1",
        "SWE_EVOLUTION_MIN_SCORED": "8",
        "SWE_TRAIN_STEPS": "250",
        "SWE_LR": "2.5e-6",
        "SWE_DPPO_DIVERGENCE_THRESHOLD": "0.2",
        "SWE_DPPO_RATIO_CAP": "2.0",
        "SWE_LOSS_CHUNKS": "16",
        "SWE_HOTRELOAD_REINSERT": "1",
        "SWE_HOTRELOAD_REINSERT_WINDOW_STEPS": "3",
        "SWE_DATA_HOT_RELOAD": "1",
        "SWE_SELECTION_WINDOW_GROUPS": "8",
        "SWE_MAX_BYPASS_GROUPS": "4",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    cfg = recipe.build_tmax_9b_tinker_recipe()
    ab = cfg.async_loop

    assert cfg.rollouter.train_dataset.data_path == "/tmp/live.jsonl"
    assert cfg.rollouter.train_dataset.include_ids_path == "/tmp/ids.txt"
    assert cfg.rollouter.train_dataset.skip_ids_path == "/tmp/skip.txt"
    assert cfg.rollouter.train_dataset.reinsert_window_samples == 3 * 32
    assert cfg.rollouter.max_context_tokens == 32768 - 2048
    assert cfg.rollouter.time_budget_sec == 2400
    assert cfg.rollouter.eval_timeout_sec == 900
    assert cfg.rollouter.strict_opening is False
    assert cfg.rollouter.format_streak_limit == 3
    assert cfg.rollouter.reward_mode == "dense"
    assert cfg.rollouter.grade_unsubmitted is True
    assert cfg.rollouter.shadow_grade_unsubmitted is False
    assert cfg.rollouter.evolution_harder_ratio == 0.75
    assert cfg.rollouter.evolution_easier_ratio == 0.1
    assert cfg.rollouter.evolution_min_scored == 8

    assert ab.num_training_steps == 250
    assert ab.group_size == 12
    assert ab.num_groups_per_train_step == 32
    assert ab.max_offpolicy_steps == 5
    assert ab.resolved_max_active_rollout_groups() == 160
    assert ab.resolved_initial_active_rollout_groups() == 64
    assert ab.group_buffer.num_groups_in_selection_window == 8
    assert ab.group_buffer.max_bypass_groups == 4
    assert ab.group_buffer.strict_fifo is False
    assert ab.training_sample_builder.drop_zero_std_reward_groups is False
    assert ab.batcher.skip_zero_advantage_samples is True
    assert ab.batcher.zero_advantage_tokens_in_loss_denominator is False
    assert ab.batcher.loss_aggregation == "token_mean"
    assert ab.batcher.packing == "next_fit"
    assert ab.batcher.batch.seq_len == 32768
    assert ab.batcher.batch.local_batch_size == 2

    assert cfg.generator.sampling.max_tokens == 8192
    assert cfg.trainer.loss.num_chunks == 16
    assert cfg.trainer.loss.loss_fn.divergence_threshold == 0.2
    assert cfg.trainer.loss.loss_fn.ratio_cap == 2.0
    assert cfg.adamw.lr == 2.5e-6

    # Explicit SWE_MAX_CONTEXT_LEN overrides SWE_TMAX_CONTEXT - 2048.
    monkeypatch.setenv("SWE_MAX_CONTEXT_LEN", "28000")
    monkeypatch.delenv("SWE_SELECTION_WINDOW_GROUPS", raising=False)
    monkeypatch.setenv("SWE_STRICT_FIFO", "1")
    cfg2 = recipe.build_tmax_9b_tinker_recipe()
    assert cfg2.rollouter.max_context_tokens == 28000
    assert cfg2.async_loop.group_buffer.strict_fifo is True
    assert cfg2.async_loop.group_buffer.resolved_num_groups_in_selection_window() == 1
    checked = _check_recipe(cfg2, cfg2.rollouter.max_context_tokens, 32768)
    assert checked["agent_context_cap"] == 28000


@pytest.mark.parametrize(
    "swe_loss,expected_qualname,expected_topk",
    [
        ("dppo", "DPPOLoss.Config", 0),
        ("dapo", "DAPOLoss.Config", 0),
        ("grpo", "GRPOLoss.Config", 0),
        ("sc", "ScoreCenteringLoss.Config", 32),
    ],
)
def test_recipe_loss_variants(
    clean_recipe_env: None,
    monkeypatch: pytest.MonkeyPatch,
    swe_loss: str,
    expected_qualname: str,
    expected_topk: int,
) -> None:
    recipe = _import_recipe()
    monkeypatch.setenv("SWE_LOSS", swe_loss)
    cfg = recipe.build_tmax_9b_tinker_recipe()
    assert type(cfg.trainer.loss.loss_fn).__qualname__ == expected_qualname
    assert cfg.generator.sampling.num_topk_logprobs == expected_topk


def test_recipe_parity_with_config_registry_when_available(
    clean_recipe_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When full TorchTitan GPU deps are present, compare directly against config_registry."""
    recipe = _import_recipe()
    try:
        from backbone.torchtitan.tmax import config_registry
    except Exception:
        pytest.skip("config_registry requires GPU-only wheels (vllm/monarch/torchstore)")

    from backbone.tinker.train import _adam, _check_recipe

    monkeypatch.setenv("SWE_VAL_SAMPLES", "0")
    monkeypatch.setenv("SWE_GROUP_SIZE", "12")
    monkeypatch.setenv("SWE_NUM_GROUPS_PER_TRAIN_STEP", "16")
    monkeypatch.setenv("SWE_OFFPOLICY_STEPS", "5")
    monkeypatch.setenv("SWE_MAX_ACTIVE_GROUPS", "80")
    monkeypatch.setenv("SWE_INITIAL_ACTIVE_GROUPS", "32")
    monkeypatch.setenv("SWE_ROLLOUT_CONCURRENCY", "944")
    monkeypatch.setenv("SWE_NUM_ROLLOUT_WORKERS", "16")
    monkeypatch.setenv("SWE_DROP_ZERO_STD", "0")
    monkeypatch.setenv("SWE_TMAX_CONTEXT", "49152")
    monkeypatch.setenv("SWE_LOSS_AGG", "token_mean")

    ref = config_registry.rl_grpo_qwen3_5_9b_tmax()
    got = recipe.build_tmax_9b_tinker_recipe()

    assert _check_recipe(got, got.rollouter.max_context_tokens, 65536) == _check_recipe(
        ref, ref.rollouter.max_context_tokens, 65536
    )
    assert _adam(got, 1.5e-5) == _adam(ref, 1.5e-5)
    assert got.async_loop.batcher.batch.seq_len == ref.async_loop.batcher.batch.seq_len
    assert got.trainer.loss.num_chunks == ref.trainer.loss.num_chunks


def test_smoke_alphabet_sort_cli_defaults_and_dry_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify smoke_alphabet_sort CLI defaults and offline --dry-run execution."""
    pytest.importorskip("torch")
    pytest.importorskip("tinker")
    pytest.importorskip("renderers")
    pytest.importorskip("datasets")

    from backbone.tinker import smoke_alphabet_sort as smoke
    from backbone.torchtitan.rl.examples.alphabet_sort import data as alphabet_data

    args = smoke.parse_args([])
    assert args.base_model == "Qwen/Qwen3.5-9B"
    assert args.steps == 6
    assert args.groups_per_step == 8
    assert args.group_size == 8
    assert args.val_samples == 16
    assert args.lora_rank == 32
    assert args.lr == 4e-5
    assert args.budget_usd == 5.0
    assert args.spend_file == "/tmp/tinker_alphabet_sort_spend.jsonl"
    assert args.dry_run is False

    # Build config check
    cfg = smoke.build_smoke_config(args)
    assert cfg.renderer.name == "qwen3_5"
    assert cfg.renderer.enable_thinking is False

    # Offline dry-run: stub HF dataset + tokenizer so test needs zero network.
    authors = (
        alphabet_data._Author("AliceZephyr", "alice", "zephyr"),
        alphabet_data._Author("BobYang", "bob", "yang"),
        alphabet_data._Author("CarolYoung", "carol", "young"),
        alphabet_data._Author("DanWalsh", "dan", "walsh"),
        alphabet_data._Author("EveVance", "eve", "vance"),
        alphabet_data._Author("FrankStone", "frank", "stone"),
        alphabet_data._Author("GraceReyes", "grace", "reyes"),
        alphabet_data._Author("HankQuinn", "hank", "quinn"),
        alphabet_data._Author("IvyPark", "ivy", "park"),
        alphabet_data._Author("JackNolan", "jack", "nolan"),
        alphabet_data._Author("KateMyers", "kate", "myers"),
        alphabet_data._Author("LiamLopez", "liam", "lopez"),
        alphabet_data._Author("MiaKing", "mia", "king"),
        alphabet_data._Author("NoahJones", "noah", "jones"),
        alphabet_data._Author("OlgaHill", "olga", "hill"),
    )
    monkeypatch.setattr(alphabet_data, "_load_authors", lambda *a, **k: authors)

    class _FakeRenderer:
        def get_stop_token_ids(self) -> list[int]:
            return [151645]

        def render_ids(self, messages, add_generation_prompt: bool = True) -> list[int]:
            assert add_generation_prompt is True
            return [101, 102, 103, 104, 105, 106]

    monkeypatch.setattr(
        smoke.RendererConfig,
        "build",
        lambda self, *, tokenizer_path: _FakeRenderer(),
    )

    dry_args = smoke.parse_args(
        ["--dry-run", "--spend-file", str(tmp_path / "spend.jsonl")]
    )
    summary = smoke.run_dry_run(dry_args)
    assert summary["mode"] == "dry_run"
    assert summary["dppo_traced"] is True
    assert summary["synthetic_datums"] == 1
    assert summary["spent_usd"] == 0.0
    assert summary["stop_token_ids"] == [151645]
    assert not (tmp_path / "spend.jsonl").exists()


def test_check_env_defaults_trl_model_to_base_model(
    clean_recipe_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check_env.py must default TRL_MODEL to --base-model and work without GPU wheels."""
    pytest.importorskip("torch")
    pytest.importorskip("tinker")
    pytest.importorskip("renderers")
    pytest.importorskip("aiohttp")

    import asyncio

    from backbone.tinker import check_env
    from backbone.torchtitan.rl.renderer import RendererConfig

    monkeypatch.delenv("TRL_MODEL", raising=False)
    monkeypatch.setattr(sys, "argv", ["check_env", "--base-model", "Qwen/Qwen3.5-9B"])

    seen_paths: list[str] = []

    class _FakeRenderer:
        def get_stop_token_ids(self) -> list[int]:
            return [151645]

    def _fake_build(self, *, tokenizer_path: str):
        seen_paths.append(tokenizer_path)
        return _FakeRenderer()

    monkeypatch.setattr(RendererConfig, "build", _fake_build)
    asyncio.run(check_env.main())
    assert seen_paths == ["Qwen/Qwen3.5-9B"]


def _extract_env_defaults(path: Path) -> dict[str, set[object]]:
    """Collect literal ``os.environ.get(KEY, DEFAULT)`` pairs from a Python file via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: dict[str, set[object]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "environ"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            key = node.args[0].value
            if isinstance(node.args[1], ast.Constant):
                found.setdefault(key, set()).add(node.args[1].value)
    return found


def test_recipe_env_defaults_match_config_registry_source() -> None:
    """Verify every shared literal SWE_*/TMAX_* default in recipe.py matches config_registry.py."""
    recipe_env = _extract_env_defaults(REPO / "backbone" / "tinker" / "recipe.py")
    registry_env = _extract_env_defaults(
        REPO / "backbone" / "torchtitan" / "tmax" / "config_registry.py"
    )
    shared = sorted(
        k for k in recipe_env if k.startswith(("SWE_", "TMAX_")) and k in registry_env
    )
    assert len(shared) >= 25
    for key in shared:
        assert recipe_env[key] <= registry_env[key], (
            f"Default mismatch for {key}: recipe={recipe_env[key]} vs "
            f"config_registry={registry_env[key]}"
        )
