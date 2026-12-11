# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A Tinker training state as a full Hugging Face model directory, for evaluation.

    python -m backbone.tinker.export_hf download \\
        --state tinker://<run>/weights/<name> --out <dir> [--base <base HF dir>] [--ref-texts 4] [--rollouts <run dir>]
    python -m backbone.tinker.export_hf merge \\
        --adapter <dir>/adapter --base <base HF dir> --out <dir>/hf
    python -m backbone.tinker.export_hf all \\
        --state tinker://... --out <hf dir> --base <base HF dir> \\
        [--ref-texts 6] [--rollouts <run dir>]   # into <hf dir>.src/, then merge
    python -m backbone.tinker.export_hf refs \\
        --state tinker://... --rollouts <run dir> --out <dir>/rollout_ref_logprobs.json --base <base HF dir>
    python -m backbone.tinker.export_hf verify --hf <hf dir> \\
        --adapter <dir>/adapter --base <base HF dir> --ref <dir>/ref_logprobs.json --report <json>   # on a GPU

``download`` opens one Tinker session (user_metadata run=export-<name>, which is
how ``billing.py`` finds its cost), loads the state, exports it with
``save_weights_external`` (what ``tinker checkpoint download`` does; sampler
checkpoints cannot be downloaded), fetches every file into ``<out>/adapter/``,
deletes the temporary export, and, with ``--ref-texts N``, scores N fixed texts
with a sampler on the same weights and with the base model, into
``<out>/ref_logprobs.json``; with ``--rollouts <run dir>`` it also scores a few of
the run's own assistant turns from rollouts drawn just before this state
(``rollout_ref_logprobs.json``), where training moved the logprobs far more than
on generic text. ``refs`` does only that second scoring, in a session of its own,
for a state exported before. ``merge`` folds the LoRA adapter into the base
safetensors (W += scale * B @ A per targeted module) and copies the base's
config and tokenizer beside it. ``verify`` scores the same texts in transformers
with the base, the merged directory and base + delta in float32, and reports
the per-token logprob differences against Tinker's trained and base scores
(over the assistant tokens only, for rollout references).

Every step logs one timestamped line per event to stdout and ``<out>/export.log``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

_EXPORT_TTL_SEC = 3600
_REF_TEXTS = (
    "The quick brown fox jumps over the lazy dog. In computing, a terminal emulator is a program "
    "that emulates a video terminal within some other display architecture.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
    "print([fibonacci(i) for i in range(10)])\n",
    "$ ls -la /app\ntotal 24\ndrwxr-xr-x 1 root root 4096 Nov 19 12:00 .\n$ cat /app/README.md\n"
    "Build the project with `make` and run the tests with `make test`.\n",
    "Photosynthesis converts light energy into chemical energy stored in glucose. The light "
    "reactions occur in the thylakoid membranes, while the Calvin cycle runs in the stroma.",
    "SELECT name, COUNT(*) AS n FROM orders JOIN customers USING (customer_id) "
    "GROUP BY name HAVING COUNT(*) > 5 ORDER BY n DESC;",
    "Ich habe gestern einen langen Spaziergang am Fluss gemacht, und das Wetter war "
    "überraschend warm für November.",
)

_LOG: Path | None = None


def log(event: str, **kw) -> None:
    line = " ".join([f"[{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}]",
                     f"event={event}"] + [f"{k}={v}" for k, v in kw.items()])
    print(line, flush=True)
    if _LOG is not None:
        with _LOG.open("a") as f:
            f.write(line + "\n")


def _tinker():
    site = os.environ.get("TINKER_SITE")
    if site and site not in sys.path:
        sys.path.append(site)
    import tinker

    return tinker


# ---------------------------------------------------------------- download
def download(state: str, out: Path, ref_texts: int, base_dir: Path, base_model: str,
             rollouts: Path | None = None) -> None:
    tinker = _tinker()
    adapter = out / "adapter"
    if (adapter / "DONE").exists():
        log("download_skip", reason="adapter/DONE exists", out=adapter)
        return
    name = state.rstrip("/").split("/")[-1]
    started = dt.datetime.now(dt.timezone.utc)
    t0 = time.monotonic()
    service = tinker.ServiceClient(user_metadata={"run": f"export-{name}"})
    status = "errored"
    try:
        training = service.create_training_client_from_state(
            state, user_metadata={"run": f"export-{name}"}).result()
        log("training_client", state=state, seconds=round(time.monotonic() - t0, 1))
        export_path = training.save_weights_external(f"export-{name}", ttl_seconds=_EXPORT_TTL_SEC).result().path
        log("exported", path=export_path, seconds=round(time.monotonic() - t0, 1))
        rest = tinker.RestClient()
        try:
            urls = rest.get_external_weights_urls(export_path).result()
            tmp = out / "adapter.partial"
            shutil.rmtree(tmp, ignore_errors=True)
            total = 0
            for fname in sorted(urls.urls):
                dest = (tmp / fname).resolve()
                if not dest.is_relative_to(tmp.resolve()):
                    raise SystemExit(f"unsafe file name in export: {fname}")
                if dt.datetime.now(dt.timezone.utc) >= urls.expires - dt.timedelta(minutes=5):
                    urls = rest.get_external_weights_urls(export_path).result()
                dest.parent.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(urls.urls[fname], timeout=120) as r, dest.open("wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                total += dest.stat().st_size
                log("file", name=fname, bytes=dest.stat().st_size)
        finally:
            try:
                rest.delete_checkpoint_from_tinker_path(export_path).result()
                log("export_deleted", path=export_path)
            except Exception as e:  # it expires on its own after the TTL
                log("export_delete_failed", path=export_path, error=repr(e)[:200], ttl_sec=_EXPORT_TTL_SEC)
        if ref_texts:
            _ref_logprobs(tinker, service, training, base_dir, base_model, ref_texts, out)
        if rollouts:
            _rollout_refs(tinker, service, training, base_dir, base_model, rollouts, state,
                          out / "rollout_ref_logprobs.json")
        status = "success"
    finally:
        service.close(status).result()
        log("session_closed", status=status, started_utc=started.strftime("%Y-%m-%dT%H:%M:%SZ"))
    shutil.rmtree(adapter, ignore_errors=True)
    tmp.rename(adapter)
    (adapter / "DONE").write_text(json.dumps({
        "state_path": state, "export_path": export_path, "bytes": total,
        "session_started_utc": started.isoformat(), "seconds": round(time.monotonic() - t0, 1),
    }, indent=1) + "\n")
    log("download_done", out=adapter, bytes=total, seconds=round(time.monotonic() - t0, 1))


def _ref_logprobs(tinker, service, training, base_dir: Path, base_model: str, n: int, out: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_dir)
    rows = [{"text": t, "tokens": tok.encode(t)} for t in _REF_TEXTS[:n]]
    _score_on_tinker(tinker, service, training, base_model, rows, out / "ref_logprobs.json", {})


def _score_on_tinker(tinker, service, training, base_model: str, rows: list, path: Path, meta: dict,
                     repeat: bool = False) -> None:
    """Each row's tokens scored by a sampler on the training client's weights and by
    the base model; a row's ``mask`` (1 = compared) limits the logged shift. With
    ``repeat`` the trained sampler scores each row a second time
    (``tinker_trained_repeat``): Tinker's own jitter, the floor under the shift."""
    trained = training.save_weights_and_get_sampling_client().result()
    base = service.create_sampling_client(base_model=base_model).result()
    for row in rows:
        mi = tinker.types.ModelInput.from_ints(row["tokens"])
        row["tinker_trained"] = lp_t = trained.compute_logprobs(mi).result()
        row["tinker_base"] = lp_b = base.compute_logprobs(mi).result()
        if repeat:
            row["tinker_trained_repeat"] = trained.compute_logprobs(mi).result()
        mask = row.get("mask") or [1] * len(lp_t)
        diffs = [abs(a - b) for a, b, m in zip(lp_t, lp_b, mask) if m and a is not None and b is not None]
        log("ref_row", tokens=len(row["tokens"]), compared=len(diffs),
            max_abs_trained_vs_base=round(max(diffs), 5),
            rms_trained_vs_base=round((sum(d * d for d in diffs) / len(diffs)) ** 0.5, 5))
    path.write_text(json.dumps({"base_model": base_model, **meta, "rows": rows}) + "\n")
    log("ref_written", path=path, rows=len(rows), tokens=sum(len(r["tokens"]) for r in rows))


# Terminus-2's answer as the policy writes it (rollout_record.parse_completion
# reads it back into these fields). The record keeps the fields, not the tokens,
# so the rebuilt text is close to, not identical with, what was sampled; both
# sides score the same token ids, which is all the comparison needs.
def _terminus_completion(turn: dict) -> str:
    if "raw" in turn and "keystrokes" not in turn:
        return f"<think>\n{turn.get('think', '')}\n</think>\n\n{turn['raw']}"
    keys = "".join(f'<keystrokes duration="1.0">{k}</keystrokes>\n' for k in turn.get("keystrokes") or [])
    done = "<task_complete>true</task_complete>\n" if turn.get("task_complete") else ""
    return (f"<think>\n{turn.get('think', '')}\n</think>\n\n<response>\n<analysis>\n{turn.get('analysis', '')}\n"
            f"</analysis>\n<plan>\n{turn.get('plan', '')}\n</plan>\n<commands>\n{keys}</commands>\n{done}</response>")


def rollout_rows(run_dir: Path, state: str, tok, n_seqs: int, max_tokens: int, prompt_tokens: int) -> tuple[list, dict]:
    """Up to ``n_seqs`` token sequences from the run's own rollouts drawn just
    before ``state`` was saved (groups below its ``next_group``), each from a
    different task: the task prompt as the user turn (cut to ``prompt_tokens``),
    then assistant turns and terminal replies in the chat template, cut at
    ``max_tokens``. The mask marks the assistant tokens, the ones compared."""
    # split("\n"), not splitlines(): that also breaks on \u2028, \x1c and the like inside JSON strings.
    ck = [json.loads(x) for x in (run_dir / "trainer" / "checkpoints.jsonl").read_text().split("\n") if x.strip()]
    rec = next((c for c in ck if c["state_path"] == state), None)
    if rec is None:
        raise SystemExit(f"{state} is not in {run_dir}/trainer/checkpoints.jsonl")
    next_group = int(rec["next_group"])
    prompts = {}
    for line in (run_dir / "inputs" / "mix.jsonl").read_text().split("\n"):
        if line.strip():
            r = json.loads(line)
            prompts[r["label"]] = r["prompt"]
    cands = []
    for f in (run_dir / "rollouts").glob("*/g*-r*.jsonl"):
        g, r = f.stem[1:].split("-r")
        if int(g) < next_group:
            cands.append((-int(g), int(r), f))
    cands.sort()
    rows, tasks = [], set()
    for neg_g, r, f in cands:
        if len(rows) >= n_seqs:
            break
        lines = [x for x in f.read_text().split("\n") if x.strip()]
        head = json.loads(lines[0])
        task = head["task"]
        if task in tasks or task not in prompts or len(lines) < 2 or head.get("infra_failed"):
            continue
        prompt_ids = tok.encode(prompts[task], add_special_tokens=False)[:prompt_tokens]
        pieces = [(tok.encode("<|im_start|>user\n", add_special_tokens=False) + prompt_ids
                   + tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False), 0)]
        for line in lines[1:]:
            turn = json.loads(line)
            pieces.append((tok.encode(_terminus_completion(turn) + "<|im_end|>", add_special_tokens=False), 1))
            if turn.get("output"):
                pieces.append((tok.encode(f"\n<|im_start|>user\n{turn['output']}<|im_end|>\n<|im_start|>assistant\n",
                                          add_special_tokens=False), 0))
        ids = [t for p, _ in pieces for t in p][:max_tokens]
        mask = [m for p, m in pieces for _ in p][:max_tokens]
        if sum(mask) < 64:
            continue
        tasks.add(task)
        rows.append({"rollout": str(f.relative_to(run_dir)), "group": -neg_g, "reward": head.get("reward"),
                     "tokens": ids, "mask": mask})
        log("ref_rollout", file=f.relative_to(run_dir), tokens=len(ids), assistant_tokens=sum(mask))
    if not rows:
        raise SystemExit(f"no usable rollouts below group {next_group} in {run_dir}/rollouts")
    return rows, {"source": "rollouts", "run_dir": str(run_dir), "state_path": state, "next_group": next_group}


def _rollout_refs(tinker, service, training, base_dir: Path, base_model: str, run_dir: Path, state: str,
                  path: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_dir)
    rows, meta = rollout_rows(run_dir, state, tok, n_seqs=4, max_tokens=1024, prompt_tokens=384)
    _score_on_tinker(tinker, service, training, base_model, rows, path, meta, repeat=True)


def refs(state: str, run_dir: Path, path: Path, base_dir: Path, base_model: str) -> None:
    """Rollout references for a state exported before: one Tinker session
    (user_metadata run=refs-<name>), the state loaded, scored, closed."""
    tinker = _tinker()
    if path.exists():
        log("refs_skip", reason="exists", path=path)
        return
    name = state.rstrip("/").split("/")[-1]
    service = tinker.ServiceClient(user_metadata={"run": f"refs-{name}"})
    status = "errored"
    started = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        training = service.create_training_client_from_state(state, user_metadata={"run": f"refs-{name}"}).result()
        log("training_client", state=state)
        _rollout_refs(tinker, service, training, base_dir, base_model, run_dir, state, path)
        status = "success"
    finally:
        service.close(status).result()
        log("session_closed", status=status, started_utc=started)


# ---------------------------------------------------------------- merge
def _adapter_tensors(adapter: Path) -> tuple[dict, dict]:
    from safetensors.torch import load_file

    cfg_path = adapter / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    tensors = {}
    for f in sorted(adapter.glob("*.safetensors")):
        tensors.update(load_file(f))
    if not tensors:
        raise SystemExit(f"no *.safetensors under {adapter}")
    return cfg, tensors


def lora_deltas(adapter: Path, base: Path) -> tuple[dict, dict, dict]:
    """(adapter meta, {base weight key: [(q/k/v part or None, A, B), ...]}, base index)."""
    cfg, ad = _adapter_tensors(adapter)
    rank = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    scale = (alpha / rank) if (rank and alpha) else 1.0
    if cfg.get("use_rslora"):
        scale = alpha / rank ** 0.5
    log("adapter", tensors=len(ad), rank=rank, alpha=alpha, scale=scale)
    # PEFT naming: <prefix>.<module path>.lora_A.weight / .lora_B.weight
    pairs: dict[str, dict] = {}
    for k, v in ad.items():
        for part in ("lora_A", "lora_B"):
            tag = f".{part}."
            if tag in k:
                pairs.setdefault(k.split(tag)[0], {})[part] = v
    if not pairs or any(len(p) != 2 for p in pairs.values()):
        raise SystemExit(f"adapter keys are not PEFT lora_A/lora_B pairs: {sorted(ad)[:8]}")
    index = json.loads((base / "model.safetensors.index.json").read_text())
    base_keys = set(index["weight_map"])

    # Tinker's export names the text model's modules as a plain Qwen3.5 causal LM
    # (model.layers.*, model.unembed_tokens); the base checkpoint is the
    # Qwen3_5ForConditionalGeneration layout (model.language_model.layers.*,
    # lm_head). Its linear-attention q/k/v are three LoRA modules over the one
    # fused in_proj_qkv, whose rows HF splits as [q | k | v] (modeling_qwen3_5.py,
    # torch.split(mixed_qkv, [key_dim, key_dim, value_dim])).
    def target(mod: str) -> tuple[str, str | None]:
        name = mod.removeprefix("base_model.model.")
        if name == "model.unembed_tokens":
            return "lm_head.weight", None
        name = name.replace("model.layers.", "model.language_model.layers.", 1)
        for part in ("q", "k", "v"):
            if name.endswith(f".linear_attn.in_proj_{part}"):
                return name[: -len(part)] + "qkv.weight", part
        return name + ".weight", None

    deltas: dict[str, list] = {}
    for m, p in pairs.items():
        key, part = target(m)
        if key not in base_keys:
            raise SystemExit(f"adapter module {m} -> {key}, not a base weight")
        deltas.setdefault(key, []).append((part, p["lora_A"], p["lora_B"]))
    for key, parts in deltas.items():
        if any(part is not None for part, _, _ in parts):
            if sorted(part for part, _, _ in parts) != ["k", "q", "v"]:
                raise SystemExit(f"{key}: fused q/k/v needs all three adapters, got {[x[0] for x in parts]}")
            parts.sort(key=lambda x: "qkv".index(x[0]))
    log("targets", base_weights=len(deltas), adapter_modules=len(pairs),
        fused_qkv=sum(1 for v in deltas.values() if len(v) == 3))
    return {"rank": rank, "alpha": alpha, "scale": scale}, deltas, index


def delta(parts: list, scale: float, shape):
    import torch

    d = torch.cat([(b.to(torch.float32) @ a.to(torch.float32)) * scale for _, a, b in parts], dim=0)
    if tuple(d.shape) != tuple(shape):
        raise SystemExit(f"delta {tuple(d.shape)} vs weight {tuple(shape)}")
    return d


def merge(adapter: Path, base: Path, out: Path) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if (out / "DONE").exists():
        log("merge_skip", reason="DONE exists", out=out)
        return
    meta_a, deltas, index = lora_deltas(adapter, base)
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    stats = []
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(base / shard, framework="pt") as f:
            meta = f.metadata()
            for k in f.keys():
                w = f.get_tensor(k)
                if k in deltas:
                    d = delta(deltas[k], meta_a["scale"], w.shape)
                    merged = (w.to(torch.float32) + d).to(w.dtype)
                    # How much of the delta survives rounding into the base dtype
                    # (bf16 keeps ~3 significant digits, so a delta far below the
                    # weight's own magnitude is partly rounded away).
                    kept = float((merged.float() - w.float()).norm()) / max(float(d.norm()), 1e-30)
                    stats.append((float(d.norm()) / float(w.float().norm()), kept))
                    w = merged
                tensors[k] = w.contiguous()
        save_file(tensors, tmp / shard, metadata=meta or {"format": "pt"})
        log("shard", name=shard, tensors=len(tensors))
    if len(stats) != len(deltas):
        raise SystemExit(f"merged {len(stats)} of {len(deltas)} adapter targets")
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy2(f, tmp / f.name)
    rel = sorted(s[0] for s in stats)
    kept = sorted(s[1] for s in stats)
    (tmp / "merge.json").write_text(json.dumps({
        "adapter": str(adapter), "base": str(base), **meta_a, "base_weights_changed": len(stats),
        "delta_over_weight_norm_median": rel[len(rel) // 2], "delta_over_weight_norm_max": rel[-1],
        "delta_norm_kept_after_cast_min": kept[0], "delta_norm_kept_after_cast_median": kept[len(kept) // 2],
        "dtype_note": "merged in float32, stored in the base checkpoint's dtype",
    }, indent=1) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    (out / "DONE").write_text("")
    log("merge_done", out=out, base_weights_changed=len(stats), rel_delta_median=f"{rel[len(rel) // 2]:.3e}",
        rel_delta_max=f"{rel[-1]:.3e}", delta_kept_median=f"{kept[len(kept) // 2]:.3f}", delta_kept_min=f"{kept[0]:.3f}")


# ---------------------------------------------------------------- verify
def verify(hf: Path, base: Path, adapter: Path, ref: Path, out: Path, probe: bool = False) -> None:
    """Score the reference texts locally under four weight sets and compare each
    with Tinker's trained and base logprobs: base bf16, the merged directory as
    the eval loads it, and base + delta in float32 (the merge without rounding)."""
    import torch
    # The checkpoint's own class, so its parameter names are the checkpoint's keys
    # (AutoModelForCausalLM gives the text-only class with renamed keys).
    from transformers import Qwen3_5ForConditionalGeneration

    data = json.loads(ref.read_text())
    meta_a, deltas, _ = lora_deltas(adapter, base)
    # Rollout references compare the assistant tokens only (row "mask").
    masks = [r.get("mask") or [1] * len(r["tokens"]) for r in data["rows"]]

    def masked(lps: list) -> list:
        return [[x if m else None for x, m in zip(row, mk)] for row, mk in zip(lps, masks)]

    def score(model) -> list:
        lps = []
        with torch.no_grad():
            for row in data["rows"]:
                ids = torch.tensor([row["tokens"]], device="cuda")
                logits = model(input_ids=ids).logits.float()
                lp = torch.log_softmax(logits[0, :-1], -1).gather(-1, ids[0, 1:, None])[:, 0]
                lps.append([None] + lp.tolist())
        return lps

    local = {}
    for label, path, dtype in (("base_bf16", base, torch.bfloat16), ("merged_file", hf, torch.bfloat16),
                               ("base_fp32", base, torch.float32)):
        t0 = time.monotonic()
        model, info = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=dtype, output_loading_info=True)
        bad = {k: sorted(v)[:5] for k, v in info.items() if k != "error_msgs" and v}
        if bad:
            raise SystemExit(f"{path}: loading info {bad}")
        model = model.to("cuda")  # no device_map: accelerate is not in the venv
        model.eval()
        local[label] = score(model)
        log("scored", model=label, seconds=round(time.monotonic() - t0, 1))
        if label == "base_fp32":
            params = dict(model.named_parameters())
            missing = sorted(set(deltas) - set(params))
            if missing:
                raise SystemExit(f"delta keys not among the model's parameters: {missing[:5]}")
            with torch.no_grad():
                for k, parts in deltas.items():
                    p = params[k]
                    p.add_(delta(parts, meta_a["scale"], p.shape).to(p.device))
            local["merged_fp32"] = score(model)
            log("scored", model="merged_fp32")
            if probe:
                # Which part of the adapter carries Tinker's trained-minus-base
                # shift: the delta of one module group at a time, and the whole
                # delta at other scales (each added, scored, then subtracted).
                with torch.no_grad():
                    for k, parts in deltas.items():
                        params[k].sub_(delta(parts, meta_a["scale"], params[k].shape).to("cuda"))
                groups = {
                    "mlp": lambda k: ".mlp." in k,
                    "self_attn": lambda k: ".self_attn." in k,
                    "linear_qkv": lambda k: "in_proj_qkv" in k,
                    "linear_z_out": lambda k: "in_proj_z" in k or "linear_attn.out_proj" in k,
                    "lm_head": lambda k: k == "lm_head.weight",
                }
                variants = [(g, f, 1.0) for g, f in groups.items()] + [
                    (f"all_x{x:g}", lambda k: True, x) for x in (4.0, 16.0, 64.0)]
                for name, sel, mult in variants:
                    keys = [k for k in deltas if sel(k)]
                    with torch.no_grad():
                        for k in keys:
                            params[k].add_(delta(deltas[k], meta_a["scale"] * mult, params[k].shape).to("cuda"))
                    local[f"probe_{name}"] = score(model)
                    with torch.no_grad():
                        for k in keys:
                            params[k].sub_(delta(deltas[k], meta_a["scale"] * mult, params[k].shape).to("cuda"))
                    log("scored", model=f"probe_{name}", weights=len(keys))
        del model
        torch.cuda.empty_cache()

    def diffs(a: list, b: list) -> dict:
        xs = [abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb) if x is not None and y is not None]
        return {"max": max(xs), "mean": sum(xs) / len(xs), "n": len(xs)}

    local = {k: masked(v) for k, v in local.items()}
    tinker_trained = masked([r["tinker_trained"] for r in data["rows"]])
    tinker_base = masked([r["tinker_base"] for r in data["rows"]])
    report = {"tinker_trained_vs_tinker_base": diffs(tinker_trained, tinker_base)}
    if all("tinker_trained_repeat" in r for r in data["rows"]):
        report["tinker_trained_vs_tinker_trained_repeat"] = diffs(
            tinker_trained, masked([r["tinker_trained_repeat"] for r in data["rows"]]))
    for label, lps in local.items():
        report[f"{label}_vs_tinker_trained"] = diffs(lps, tinker_trained)
        report[f"{label}_vs_tinker_base"] = diffs(lps, tinker_base)
    report["merged_file_vs_merged_fp32"] = diffs(local["merged_file"], local["merged_fp32"])
    report["base_bf16_vs_merged_fp32"] = diffs(local["base_bf16"], local["merged_fp32"])
    # The decisive check: Tinker's trained-minus-base shift per token (its own
    # kernels on both sides, so its serving numerics cancel) against the same
    # shift computed locally in float32. A correct merge gives correlation near 1
    # and slope near 1; the absolute differences above are dominated by the two
    # stacks' numerics whenever the adapter's effect is small.
    d_t = [x - y for ra, rb in zip(tinker_trained, tinker_base) for x, y in zip(ra, rb) if x is not None and y is not None]
    shift = {}
    # merged_file is bf16, so its own shift is taken against base_bf16.
    for label in [x for x in local if x in ("merged_fp32", "merged_file") or x.startswith("probe_")]:
        ref_base = local["base_bf16" if label == "merged_file" else "base_fp32"]
        d_l = [x - y for ra, rb in zip(local[label], ref_base) for x, y in zip(ra, rb)
               if x is not None and y is not None]
        n = len(d_t)
        mt, ml = sum(d_t) / n, sum(d_l) / n
        cov = sum((a - mt) * (b - ml) for a, b in zip(d_t, d_l))
        vt = sum((a - mt) ** 2 for a in d_t)
        vl = sum((b - ml) ** 2 for b in d_l)
        shift[label] = {"n": n, "corr": cov / max((vt * vl) ** 0.5, 1e-30), "slope_local_on_tinker": cov / max(vt, 1e-30),
                        # Tinker's jitter sits in d_t, which biases the slope above toward 0;
                        # regressed the other way, the local fp32 shift is the clean regressor.
                        "slope_tinker_on_local": cov / max(vl, 1e-30),
                        "rms_tinker": (sum(a * a for a in d_t) / n) ** 0.5, "rms_local": (sum(b * b for b in d_l) / n) ** 0.5}
        log("shift", model=label, **{k: f"{v:.4f}" for k, v in shift[label].items()})
    report_shift = shift
    out.write_text(json.dumps({"hf": str(hf), "base": str(base), "adapter": str(adapter), "ref": str(ref),
                               "abs_logprob_diff": report, "trained_minus_base_shift": report_shift,
                               "local": local}, indent=1) + "\n")
    for k, v in report.items():
        log("verify", pair=k, max=f"{v['max']:.5f}", mean=f"{v['mean']:.5f}", tokens=v["n"])


def main() -> None:
    global _LOG
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download", help="adapter (+ reference logprobs) into --out/")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("all", help="download into <out>.src/, merge into <out>/")
    p.add_argument("--out", type=Path, required=True, help="the HF directory to produce")
    for p in (sub.choices["download"], sub.choices["all"]):
        p.add_argument("--state", required=True, help="tinker://<run>/weights/<name> (a training state)")
        p.add_argument("--ref-texts", type=int, default=0, help="score this many fixed texts for verify")
        p.add_argument("--base", type=Path, required=p is sub.choices["all"],
                       help="the base model's HF directory (download needs it only with --ref-texts or --rollouts)")
        p.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
        p.add_argument("--rollouts", type=Path, help="the state's run directory: also score rollout references")
    p = sub.add_parser("refs", help="rollout references for an exported state, in a session of its own")
    p.add_argument("--state", required=True)
    p.add_argument("--rollouts", type=Path, required=True, help="the state's run directory")
    p.add_argument("--out", type=Path, required=True, help="the JSON to write (verify --ref)")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    p = sub.add_parser("merge")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("verify")
    p.add_argument("--hf", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--probe", action="store_true", help="also score each module group's delta alone and the "
                   "whole delta at x4/x16/x64")
    args = ap.parse_args()
    if args.cmd in ("download", "all"):
        if args.base is None and (args.ref_texts or args.rollouts):
            ap.error("--base is required with --ref-texts or --rollouts")
        src = args.out if args.cmd == "download" else args.out.with_name(args.out.name + ".src")
        src.mkdir(parents=True, exist_ok=True)
        _LOG = src / "export.log"
        log("start", cmd=args.cmd, state=args.state, out=args.out)
        download(args.state, src, args.ref_texts, args.base, args.base_model, args.rollouts)
        if args.cmd == "all":
            merge(src / "adapter", args.base, args.out)
    elif args.cmd == "refs":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _LOG = args.out.with_suffix(".log")
        log("start", cmd="refs", state=args.state, out=args.out)
        refs(args.state, args.rollouts, args.out, args.base, args.base_model)
    elif args.cmd == "merge":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _LOG = args.out.parent / "export.log"
        merge(args.adapter, args.base, args.out)
    else:
        _LOG = args.report.parent / "export.log"
        verify(args.hf, args.base, args.adapter, args.ref, args.report, args.probe)


if __name__ == "__main__":
    main()
