"""Native LoopBridge & Distilled Serving Plugin for Thinking Machines' Official vLLM Engine.

Adapted from vLLM / Thinking Machines Inkling-2 vLLM engine (`vllm.models.inkling2`, Apache-2.0).

Serves Inkling-2-Mini and VarLoop 26.4B LoopBridge (m/n, e.g. 4/3, 4/2, 4/1, 3/2, 3/1), Training-Free
(m/n), and param-matched Distilled (n/n) directly inside official vLLM (`vllm.models.inkling2`),
keeping 100% of the quantized MoE experts shared zero-copy in VRAM and running full CUDA
Graphs (`Inkling2FA4RelAttentionKernel` + fused MoE + `INKLING_SCONV_SWA`).

Architecture:
  - Distilled (n/n): folds trained non-expert deltas directly into loaded vLLM weights at startup
    (0 extra VRAM, 0 runtime overhead, native `loop_num_passes=n` speed).
  - LoopBridge (m/n) & Training-Free (m/n):
      * Keeps frozen base non-expert weights for m-pass prefill (bit-exact Original m/m prefill).
      * Keeps static merged decode-side non-expert weight buffers (~0.95 GiB total across layers 6..23)
        sharing 100% of the 25B quantized MoE experts zero-copy.
      * Pure Prefill (`num_prefill_tokens > 0, num_decode_tokens == 0`): runs all m passes with frozen
        base weights, then folds Global-3 Cross-Pass KV Fusion maps (L11, L17, L23) ONCE into the
        prefilled PagedAttention KV cache slots (`slot_mapping`) of aligned decode pass(es).
      * Pure Decode (`num_prefill_tokens == 0`, including CUDA Graph capture & replay): runs ONLY n
        core passes reading from aligned KV/conv slots using static decode-side buffers.
      * Step-0 (`y_0`) Boundary Note: vLLM prefills all prompt tokens (including `prompt[-1]`) at m
        passes to emit `y_0` from frozen base weights, then folds KV maps over `prompt` before
        decoding `y_1..` at n passes (whereas the HF reference in `inkling/model.py` decodes
        `prompt[-1]` at n passes). Archived `inkling/results/systems_parity_poisson/parity_lb_*.log`
        (96.8--97.9% 31-step top-1 parity; 100.0% at 11.8K) was recorded prior to the `PIECEWISE`
        (`<= 512`-token) CUDA-graph prefill guard (`short_128` = 36 tok); with the `PIECEWISE` and
        twin-`G_full` prefill guards below, `<= 512`-token prefill logprob parity vs. eager is `0.0000`.

  Activation & Multi-Turn Policies:
  Running `python -m inkling.vllm_loopbridge serve ...` automatically injects a `sitecustomize.py`
  bootstrap directory onto `PYTHONPATH` so the vLLM patch activates in both the API server and
  spawned V1 `EngineCore` workers with zero manual setup (optional `install-hook` writes an equivalent
  `.pth` hook). Chunked prefill is supported with 100% exactness; multi-turn Automatic Prefix Caching
  (APC) is supported losslessly via Policy I-exact (`--multi-turn-policy inc_exact --enable-prefix-caching`),
  which writes mapped Global-3 KV into a dedicated shadow pool while leaving raw m-pass APC blocks
  untouched (`--multi-turn-policy reprefill` disables APC for full re-prefill control runs).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from torch import nn


_INSTALLED = False


def _lora_delta(state: dict[str, torch.Tensor], prefix: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    ka = f"{prefix}.lora_a"
    kb = f"{prefix}.lora_b"
    if ka not in state or kb not in state:
        return None
    a = state[ka].to(device=device, dtype=torch.float32)
    b = state[kb].to(device=device, dtype=torch.float32)
    return (b @ a).to(dtype)


class _AttnResShadow(nn.Module):
    """Lightweight nn.Module shadow holding merged decode-side AttnRes queries."""

    def __init__(self, attn_queries: list[torch.Tensor], mlp_queries: list[torch.Tensor], output_query: torch.Tensor):
        super().__init__()
        self.attn_queries = nn.ParameterList(nn.Parameter(t, requires_grad=False) for t in attn_queries)
        self.mlp_queries = nn.ParameterList(nn.Parameter(t, requires_grad=False) for t in mlp_queries)
        self.output_query = nn.Parameter(output_query, requires_grad=False)


def _apply_delta_to_vllm_model(
    model,
    trainable_state: dict[str, torch.Tensor],
    sys_cfg: dict,
    in_place: bool,
) -> dict:
    """Apply HF InklingLoopBridgeSystem trainable_state to a loaded vLLM Inkling2LoopModel.

    If `in_place=True` (Distilled n/n): mutates loaded base weights directly (0 extra VRAM).
    If `in_place=False` (LoopBridge m/n): attaches static `_lb_*_dec` GPU buffers (~0.95 GiB total)
    so prefill reads frozen base weights and decode CUDA graphs read static decode buffers cleanly.
    """
    dev = model.embed_tokens.weight.device
    hidden = model.config.hidden_size
    scale = hidden**-0.5
    core = model.loop_core
    num_layers = len(model.layers)
    extra_bytes = 0

    # 1. AttnRes query deltas (attn_queries, mlp_queries, output_query)
    if not in_place:
        attn_q_dec = [p.detach().clone() for p in model.attn_res.attn_queries]
        mlp_q_dec = [p.detach().clone() for p in model.attn_res.mlp_queries]
        out_q_dec = model.attn_res.output_query.detach().clone()
    else:
        attn_q_dec = list(model.attn_res.attn_queries)
        mlp_q_dec = list(model.attn_res.mlp_queries)
        out_q_dec = model.attn_res.output_query

    for i in range(num_layers):
        k_aq = f"base.model.layers.{i}.attention_input.delta_query"
        if k_aq in trainable_state and i >= 1:
            dq = trainable_state[k_aq].to(device=dev, dtype=torch.float32).view_as(attn_q_dec[i - 1])
            attn_q_dec[i - 1].data.add_(dq * scale)
        k_mq = f"base.model.layers.{i}.mlp_input.delta_query"
        if k_mq in trainable_state:
            dq = trainable_state[k_mq].to(device=dev, dtype=torch.float32).view_as(mlp_q_dec[i])
            mlp_q_dec[i].data.add_(dq * scale)

    k_fq = "base.model.final_input.delta_query"
    if k_fq in trainable_state:
        dq = trainable_state[k_fq].to(device=dev, dtype=torch.float32).view_as(out_q_dec)
        out_q_dec.data.add_(dq * scale)

    if not in_place:
        model._lb_attn_res_dec = _AttnResShadow(attn_q_dec, mlp_q_dec, out_q_dec)
        extra_bytes += sum(t.numel() * t.element_size() for t in attn_q_dec + mlp_q_dec + [out_q_dec])

    # 2. Message queries delta (for n >= 2 decode)
    if hasattr(model, "message_queries"):
        msg_q_dec = model.message_queries if in_place else model.message_queries.detach().clone()
        k_msg = "base.model.message_input.delta_query"
        if k_msg in trainable_state:
            dq = trainable_state[k_msg].to(device=dev, dtype=torch.float32).view_as(msg_q_dec)
            msg_q_dec.data.add_(dq * scale)
        if not in_place:
            model.register_buffer("_lb_message_queries_dec", msg_q_dec, persistent=False)
            extra_bytes += msg_q_dec.numel() * msg_q_dec.element_size()

    # 3. Per-layer attention (qkvr, wo_ud), MoE router gate, and message controllers
    for i, layer in enumerate(model.layers):
        attn = layer.attn
        qkvr_w = attn.qkvr.weight
        wo_w = attn.wo_ud.weight

        # Build qkvr delta across the 6 packed slices: [q, r, gate, sink, k, v]
        slice_prefixes = [
            f"base.model.layers.{i}.self_attn.q_proj.linear",
            f"base.model.layers.{i}.self_attn.relative_position_bias.linear",
            f"base.model.layers.{i}.self_attn.o_proj.gate_proj",
            f"base.model.layers.{i}.self_attn.sink_proj",
            f"base.model.layers.{i}.self_attn.k_proj.linear",
            f"base.model.layers.{i}.self_attn.v_proj.linear",
        ]
        deltas = [_lora_delta(trainable_state, pref, qkvr_w.dtype, dev) for pref in slice_prefixes]
        if any(d is not None for d in deltas):
            target_qkvr = qkvr_w if in_place else qkvr_w.detach().clone()
            row = 0
            for sz, d in zip(attn.split_sizes[:6], deltas):
                if d is not None:
                    assert d.shape == (sz, qkvr_w.shape[1]), (
                        f"Layer {i} qkvr slice shape mismatch: got {d.shape}, expected {(sz, qkvr_w.shape[1])}"
                    )
                    target_qkvr.data[row : row + sz].add_(d)
                row += sz
            if not in_place:
                attn.register_buffer("_lb_qkvr_dec", target_qkvr, persistent=False)
                extra_bytes += target_qkvr.numel() * target_qkvr.element_size()

        d_wo = _lora_delta(trainable_state, f"base.model.layers.{i}.self_attn.o_proj.linear", wo_w.dtype, dev)
        if d_wo is not None:
            target_wo = wo_w if in_place else wo_w.detach().clone()
            assert d_wo.shape == target_wo.shape, f"Layer {i} wo_ud mismatch: {d_wo.shape} vs {target_wo.shape}"
            target_wo.data.add_(d_wo)
            if not in_place:
                attn.register_buffer("_lb_wo_dec", target_wo, persistent=False)
                extra_bytes += target_wo.numel() * target_wo.element_size()

        # MoE router gate delta (fp32)
        k_gate = f"base.model.layers.{i}.mlp.gate.delta_weight"
        if k_gate in trainable_state:
            dg = trainable_state[k_gate].to(device=dev, dtype=layer.mlp.gate.weight.dtype)
            target_gate = layer.mlp.gate.weight if in_place else layer.mlp.gate.weight.detach().clone()
            assert dg.shape == target_gate.shape, f"Layer {i} router gate mismatch: {dg.shape} vs {target_gate.shape}"
            target_gate.data.add_(dg)
            if not in_place:
                layer.mlp._lb_gate_weight_dec = nn.Parameter(target_gate, requires_grad=False)
                extra_bytes += target_gate.numel() * target_gate.element_size()

        # Message controller down_proj LoRAs (core layers only, for n >= 2)
        if i in core and hasattr(layer, "controller_down"):
            mg_names = ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate")
            mg_deltas = [
                _lora_delta(
                    trainable_state,
                    f"base.model.layers.{i}.{gname}.down_proj",
                    layer.controller_down.dtype,
                    dev,
                )
                for gname in mg_names
            ]
            if any(d is not None for d in mg_deltas):
                target_cd = layer.controller_down if in_place else layer.controller_down.detach().clone()
                for s_idx, d in enumerate(mg_deltas):
                    if d is not None:
                        target_cd.data[s_idx].add_(d)
                if not in_place:
                    layer.register_buffer("_lb_controller_down_dec", target_cd, persistent=False)
                    extra_bytes += target_cd.numel() * target_cd.element_size()

    # 4. Prompt KV maps (Cross-Pass or Single-Pass, Global-3 or All-18) for LoopBridge
    kv_bundle = None
    if not in_place and any(k.startswith("kv_maps.") for k in trainable_state):
        kv_map_layers = sys_cfg.get("kv_map_layers", "all")
        cross_pass = bool(sys_cfg.get("kv_map_cross_pass", False))
        local_ids = set(model.config.local_layer_ids)
        if kv_map_layers == "global":
            loop_layers = [l for l in core if l not in local_ids]
            post_layers = [l for l in range(core.stop, num_layers) if l not in local_ids]
        else:
            loop_layers = list(core)
            post_layers = list(range(core.stop, num_layers))

        kv_bundle = {
            "cross_pass": cross_pass,
            "max_prefill_passes": int(sys_cfg.get("max_prefill_passes", model.config.num_loop_passes)),
            "loop_layers": loop_layers,
            "post_layers": post_layers,
            "k_loop": {},
            "v_loop": {},
            "k_post": {},
            "v_post": {},
        }
        for key, val in trainable_state.items():
            if not key.startswith("kv_maps."):
                continue
            parts = key.split(".")
            # kv_maps.{k_loop,v_loop,k_post,v_post}.{n}
            kind, n_str = parts[1], parts[2]
            t = val.to(device=dev, dtype=torch.float32)
            kv_bundle[kind][int(n_str)] = t
            extra_bytes += t.numel() * t.element_size()
        if cross_pass and kv_bundle["k_loop"]:
            first_kl = next(iter(kv_bundle["k_loop"].values()))
            kv_bundle["max_prefill_passes"] = int(first_kl.shape[2])

    return {"extra_mb": round(extra_bytes / (1024 * 1024), 2), "kv_bundle": kv_bundle}


def _aligned_pass_indices(m: int, n: int, pairing: str = "tail") -> list[int]:
    if pairing == "anchored" and n >= 2 and m > n:
        return [0] + [min(max(m - n + k, 1), m - 1) for k in range(1, n)]
    return [min(max(m - n + k, 0), m - 1) for k in range(n)]


@torch.no_grad()
def _fold_request_kv_maps(
    model,
    kv_bundle: dict,
    m: int,
    n: int,
    block_tables,
    layer_to_gid: dict[str, int],
    req_idx: int,
    prompt_len: int,
    pass_pairing: str = "tail",
    start_pos: int = 0,
    write_to_shadow: bool = False,
) -> None:
    """Apply LoopBridge Cross-Pass Global-3 KV Fusion ONCE for a request right after its final prefill chunk.

    Operates over prompt token positions start_pos..prompt_len-1 via the request's physical block table,
    so chunked prefill, suffix-only APC folding, and Global-3 Dual-View Shadow (`write_to_shadow=True`,
    keeping raw m-pass prefill KV untouched for clean multi-turn APC) work
    with 100% exactness for any prompt length (1..1M tokens) and zero CUDA Graph interference.
    """
    if kv_bundle is None or prompt_len <= 0 or start_pos >= prompt_len:
        return
    if n not in kv_bundle["k_loop"]:
        raise KeyError(
            f"LoopBridge checkpoint does not contain KV bridge maps for decode depth n={n} "
            f"(available: {sorted(kv_bundle['k_loop'].keys())})."
        )

    cross_pass = kv_bundle["cross_pass"]
    max_m = kv_bundle["max_prefill_passes"]
    kd_loop = kv_bundle["k_loop"][n]
    vd_loop = kv_bundle["v_loop"][n]
    kd_post = kv_bundle["k_post"][n]
    vd_post = kv_bundle["v_post"][n]

    def _get_blk_off(layer_name: str, block_size: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
        gid = layer_to_gid.get(layer_name)
        if gid is None:
            return None
        num_blks = (prompt_len + block_size - 1) // block_size
        bt = block_tables.block_tables[gid].gpu[req_idx, :num_blks].long()
        blk = bt.unsqueeze(1).expand(num_blks, block_size).reshape(-1)[:prompt_len]
        off = torch.arange(block_size, device=dev, dtype=torch.long).unsqueeze(0).expand(num_blks, block_size).reshape(-1)[:prompt_len]
        return blk, off

    # 1. Core loop layers (e.g. L11, L17 for Global-3)
    for idx, layer_id in enumerate(kv_bundle["loop_layers"]):
        attn = model.layers[layer_id].attn
        p0_name, p0_cache = attn._pass_cache(0)
        if p0_cache.numel() == 0:
            continue
        k_caches = []
        v_caches = []
        block_size = 0
        for p in range(m):
            _, pc = attn._pass_cache(p)
            kc, vc = attn._split_kv_cache(pc)  # [num_blocks, block_size, H_kv, D]
            block_size = kc.shape[1]
            k_caches.append(kc)
            v_caches.append(vc)
        bo = _get_blk_off(p0_name, block_size, k_caches[0].device)
        if bo is None:
            continue
        blk, off = bo
        # Belt-and-suspenders block-alignment guard: never mutate any shared APC prefix block
        # in place; when writing to private shadow buffers (`inc_exact`), preserve exact start_pos
        # so unaligned preemption-resume recomputed tokens are not skipped.
        s0 = ((int(start_pos) + block_size - 1) // block_size) * block_size if (start_pos > 0 and not write_to_shadow) else int(start_pos)
        if s0 >= prompt_len:
            continue
        paired_passes = _aligned_pass_indices(m, n, pass_pairing)
        sh_dict = getattr(attn, "_lb_shadow_caches", None) if write_to_shadow else None
        dst_k = {}
        dst_v = {}
        for j in paired_passes:
            if sh_dict is not None and j in sh_dict:
                dk, dv = attn._split_kv_cache(sh_dict[j])
                dst_k[j], dst_v[j] = dk, dv
            else:
                dst_k[j], dst_v[j] = k_caches[j], v_caches[j]
        chunk_sz = 32768
        for c_start in range(s0, prompt_len, chunk_sz):
            c_end = min(prompt_len, c_start + chunk_sz)
            cb, co = blk[c_start:c_end], off[c_start:c_end]
            if cross_pass:
                if m > max_m:
                    raise ValueError(f"Cross-pass KV bridge supports m <= {max_m}, got m={m}")
                k_src = [k_caches[p][cb, co].float() for p in range(m)]
                v_src = [v_caches[p][cb, co].float() for p in range(m)]
                slot_offset = max_m - m
                out_pairs = []
                for k_pass, j in enumerate(paired_passes):
                    k_out = k_src[j].clone()
                    v_out = v_src[j].clone()
                    for p in range(m):
                        if pass_pairing == "anchored" and m < max_m and p == 0:
                            ps = 0
                        else:
                            ps = max(0, min(max_m - 1, slot_offset + p))
                        k_out.add_(torch.einsum("nhi,hoi->nho", k_src[p], kd_loop[k_pass, idx, ps]))
                        v_out.add_(torch.einsum("nhi,hoi->nho", v_src[p], vd_loop[k_pass, idx, ps]))
                    out_pairs.append((j, k_out, v_out))
                for j, k_out, v_out in out_pairs:
                    dst_k[j][cb, co] = k_out.to(dst_k[j].dtype)
                    dst_v[j][cb, co] = v_out.to(dst_v[j].dtype)
            else:
                for k_pass, j in enumerate(paired_passes):
                    ks = k_caches[j][cb, co].float()
                    vs = v_caches[j][cb, co].float()
                    k_out = ks + torch.einsum("nhi,hoi->nho", ks, kd_loop[k_pass, idx])
                    v_out = vs + torch.einsum("nhi,hoi->nho", vs, vd_loop[k_pass, idx])
                    dst_k[j][cb, co] = k_out.to(dst_k[j].dtype)
                    dst_v[j][cb, co] = v_out.to(dst_v[j].dtype)

    # 2. Post-loop coda layers (e.g. L23 for Global-3)
    for idx, layer_id in enumerate(kv_bundle["post_layers"]):
        attn = model.layers[layer_id].attn
        p0_name, p0_cache = attn._pass_cache(0)
        if p0_cache.numel() == 0:
            continue
        kc, vc = attn._split_kv_cache(p0_cache)
        sh_dict = getattr(attn, "_lb_shadow_caches", None) if write_to_shadow else None
        if sh_dict is not None and 0 in sh_dict:
            dst_kc, dst_vc = attn._split_kv_cache(sh_dict[0])
        else:
            dst_kc, dst_vc = kc, vc
        block_size = kc.shape[1]
        bo = _get_blk_off(p0_name, block_size, kc.device)
        if bo is None:
            continue
        blk, off = bo
        s0 = ((int(start_pos) + block_size - 1) // block_size) * block_size if (start_pos > 0 and not write_to_shadow) else int(start_pos)
        if s0 >= prompt_len:
            continue
        chunk_sz = 32768
        for c_start in range(s0, prompt_len, chunk_sz):
            c_end = min(prompt_len, c_start + chunk_sz)
            cb, co = blk[c_start:c_end], off[c_start:c_end]
            ks = kc[cb, co].float()
            vs = vc[cb, co].float()
            k_out = ks + torch.einsum("nhi,hoi->nho", ks, kd_post[idx])
            v_out = vs + torch.einsum("nhi,hoi->nho", vs, vd_post[idx])
            dst_kc[cb, co] = k_out.to(dst_kc.dtype)
            dst_vc[cb, co] = v_out.to(dst_vc.dtype)


def install_vllm_patch(cfg_path: str | Path | None = None) -> None:
    """Install the LoopBridge / Distilled monkey-patch into vLLM's Inkling2Loop classes."""
    global _INSTALLED
    if _INSTALLED:
        return
    cfg_str = str(cfg_path) if cfg_path is not None else os.environ.get("LOOPBRIDGE_VLLM_CFG", "")
    if not cfg_str:
        return
    cfg = json.loads(Path(cfg_str).read_text())
    mode = cfg["mode"]  # "distilled", "training_free", "loopbridge"
    m = int(cfg.get("m", 3))
    n = int(cfg.get("n", 1))
    ckpt_path = cfg.get("checkpoint")
    cfg_pairing = cfg.get("pass_pairing")
    mt_policy = cfg.get("multi_turn_policy", "reprefill")  # reprefill, d0, suffix_fold, inc_clean, inc_exact

    from vllm.forward_context import get_forward_context
    from vllm.models.inkling2.nvidia import attention as ink_attn_mod
    from vllm.models.inkling2.nvidia import loop as ink_loop_mod
    from vllm.models.inkling2.nvidia import moe as ink_moe_mod
    from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
    from vllm.models.inkling2.nvidia.ops.linear import linear
    from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import (
        qkv_bmm,
        sm12x_bf16_ll_gemm,
        use_qkv_bmm,
        use_sm12x_bf16_ll_gemm,
    )
    from vllm.models.inkling2.nvidia.ops.loop import blend_rms_norm, pair_rms_norm
    from vllm.models.inkling2.nvidia.sconv import conv_metadata

    # --- 1. Patch process_weights_after_loading to load checkpoint deltas ---
    orig_process = ink_loop_mod.Inkling2LoopModel.process_weights_after_loading

    def _patched_process_weights_after_loading(self) -> None:
        orig_process(self)
        self._lb_mode = mode
        self._lb_m = m
        self._lb_n = n
        self._lb_kv_bundle = None
        self._lb_pass_pairing = cfg_pairing or "tail"
        if mode in ("loopbridge", "distilled") and not ckpt_path:
            raise ValueError(f"LoopBridge vLLM mode='{mode}' requires an explicit --checkpoint path.")
        if ckpt_path:
            if not Path(ckpt_path).is_file():
                raise FileNotFoundError(f"LoopBridge checkpoint not found: {ckpt_path}")
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = saved["trainable_state"]
            sys_cfg = saved.get("system_config", {})
            self._lb_pass_pairing = cfg_pairing or sys_cfg.get("pass_pairing", "tail")
            in_place = mode == "distilled"
            info = _apply_delta_to_vllm_model(self, state, sys_cfg, in_place=in_place)
            self._lb_kv_bundle = info["kv_bundle"]
            if mode == "loopbridge" and self._lb_kv_bundle is not None and n not in self._lb_kv_bundle["k_loop"]:
                raise KeyError(
                    f"Checkpoint {ckpt_path} has no KV maps for target n={n} "
                    f"(available: {sorted(self._lb_kv_bundle['k_loop'].keys())})."
                )
            print(
                f"[LoopBridge-vLLM] Loaded {mode} ({m}/{n}, pairing={self._lb_pass_pairing}) from {ckpt_path} "
                f"(in_place={in_place}, extra_vram={info['extra_mb']} MB, "
                f"kv_maps={info['kv_bundle'] is not None})",
                flush=True,
            )
        else:
            print(f"[LoopBridge-vLLM] Active {mode} ({m}/{n}, pairing={self._lb_pass_pairing}) without checkpoint", flush=True)

    ink_loop_mod.Inkling2LoopModel.process_weights_after_loading = _patched_process_weights_after_loading

    # For Distilled mode, in-place weight folding is all we need!
    if mode == "distilled":
        _INSTALLED = True
        return

    # --- 2. For LoopBridge / Training-Free: patch Attention, MoE, Blend, LoopModel.forward, CudaGraphManager, and ModelRunner ---
    # `_state["step_is_decode"]` is set by GPUModelRunner.execute_model BEFORE forward/CUDA-graph capture.
    # `_EXTRA` guards PIECEWISE capture/replay and shared-pool twin G_full (m-pass) graphs for 1-token APC prefills.
    _state = {"decode_mode": False, "step_is_decode": False, "scheduler_active": False}
    _EXTRA = {"force_m_pass": False, "capture_phase": None}

    orig_attn_project = ink_attn_mod.Inkling2Attention._project
    orig_attn_forward = ink_attn_mod.Inkling2Attention.forward
    orig_pass_cache = ink_attn_mod.Inkling2Attention._pass_cache

    if mt_policy == "inc_exact":
        def _patched_pass_cache(self, pass_idx: int) -> tuple[str, torch.Tensor]:
            lname, raw_cache = orig_pass_cache(self, pass_idx)
            if _state["decode_mode"] and hasattr(self, "_lb_shadow_caches"):
                sh = self._lb_shadow_caches.get(pass_idx)
                if sh is not None:
                    return lname, sh
            return lname, raw_cache

        ink_attn_mod.Inkling2Attention._pass_cache = _patched_pass_cache

    def _patched_attn_project(self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor):
        if not _state["decode_mode"] or not hasattr(self, "_lb_qkvr_dec"):
            return orig_attn_project(self, x_q, x_k, x_v)
        weight = self._lb_qkvr_dec
        if x_k is x_q and x_v is x_q:
            projected = linear(x_q, weight)
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        if use_qkv_bmm(x_q, x_k, x_v, weight):
            projected = qkv_bmm(x_q, x_k, x_v, weight, q_side, k_end)
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_proj_w = weight[: sum(self.q_side_splits)]
        projected = linear(x_q, q_proj_w)
        k = linear(x_k, weight[q_side:k_end])
        v = linear(x_v, weight[k_end : k_end + kv_size])
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    def _patched_attn_forward(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        if not _state["decode_mode"] or not hasattr(self, "_lb_wo_dec"):
            return orig_attn_forward(self, positions, x_q, x_k, x_v, tau, out, pass_idx)
        if self.is_local and x_k is None:
            x_k = x_v = x_q
        assert x_k is not None and x_v is not None
        q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v)
        output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
        self._attention(
            positions,
            q,
            r,
            gate,
            sinks,
            k,
            v,
            self.k_sconv.dynamic_taps(x_k),
            self.v_sconv.dynamic_taps(x_v),
            tau,
            output,
            pass_idx,
        )
        return linear(output, self._lb_wo_dec, out)

    ink_attn_mod.Inkling2Attention._project = _patched_attn_project
    ink_attn_mod.Inkling2Attention.forward = _patched_attn_forward

    # Patch MoE gate routing weight selection in decode mode (100% static pointer for CUDA graphs!)
    orig_moe_forward = ink_moe_mod.Inkling2MoE.forward

    def _patched_moe_forward(self, x: torch.Tensor, reduce: bool = True, pass_idx: int = 0) -> torch.Tensor:
        if not _state["decode_mode"] or not hasattr(self, "_lb_gate_weight_dec"):
            return orig_moe_forward(self, x, reduce=reduce, pass_idx=pass_idx)
        saved_w = self.gate.weight
        self.gate.weight = self._lb_gate_weight_dec
        try:
            return orig_moe_forward(self, x, reduce=reduce, pass_idx=pass_idx)
        finally:
            self.gate.weight = saved_w

    ink_moe_mod.Inkling2MoE.forward = _patched_moe_forward

    # Patch LoopDecoderLayer.blend for message controller decode weights
    orig_blend = ink_loop_mod.Inkling2LoopDecoderLayer.blend

    def _patched_blend(self, streams, dest, message, norm_weight, norm_eps):
        if not _state["decode_mode"] or not hasattr(self, "_lb_controller_down_dec"):
            return orig_blend(self, streams, dest, message, norm_weight, norm_eps)
        pair = pair_rms_norm(dest, message)
        down = self._lb_controller_down_dec[streams]
        up = self.controller_gain_forget[streams]
        if use_sm12x_bf16_ll_gemm(pair, down):
            hidden = sm12x_bf16_ll_gemm(pair, down)
            gain_forget = sm12x_bf16_ll_gemm(hidden, up, out_dtype=torch.float32)
        else:
            hidden = torch.bmm(pair, down.transpose(1, 2))
            gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)

    ink_loop_mod.Inkling2LoopDecoderLayer.blend = _patched_blend

    # Patch Inkling2LoopModel.forward to dispatch Pure-Decode (n passes + decode weights) vs Prefill (m passes + KV fold)
    orig_loop_forward = ink_loop_mod.Inkling2LoopModel.forward

    def _is_pure_decode_batch(self, attn_metadata) -> tuple[bool, bool]:
        """Return (is_pure_decode, has_prefill)."""
        if not isinstance(attn_metadata, dict):
            return False, False
        layer0_name = self.layers[0].attn.prefix
        md = attn_metadata.get(layer0_name)
        if md is None:
            return False, False
        n_dec = getattr(md, "num_decode_tokens", 0)
        n_pre = getattr(md, "num_prefill_tokens", 0)
        return (n_pre == 0 and n_dec > 0), (n_pre > 0)

    def _patched_loop_forward(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        attn_metadata = get_forward_context().attn_metadata
        is_pure_decode, has_prefill = _is_pure_decode_batch(self, attn_metadata)
        # During FULL decode CUDA graph capture or pure-decode execution, execute_model sets step_is_decode=True
        use_decode_path = is_pure_decode or _state["step_is_decode"]

        if not use_decode_path:
            # Verify pure-prefill once real Scheduler is active (startup warmup intentionally tests mixed batches)
            if has_prefill and _state["scheduler_active"] and isinstance(attn_metadata, dict):
                md0 = attn_metadata.get(self.layers[0].attn.prefix)
                n_dec0 = getattr(md0, "num_decode_tokens", 0) if md0 is not None else 0
                if n_dec0 > 0:
                    raise RuntimeError(
                        f"[LoopBridge-vLLM] Unexpected mixed prefill+decode batch (n_dec={n_dec0})! "
                        "Pure-phase scheduler separation must be active."
                    )
            # Prefill (or prefill profile/piecewise capture): frozen base m-pass forward
            _state["decode_mode"] = False
            return orig_loop_forward(self, positions, inputs_embeds)

        # --- PURE DECODE PATH (CUDA Graph captured & replayed at native n-pass speed!) ---
        _state["decode_mode"] = True
        try:
            num_tokens, hidden = inputs_embeds.shape
            core = self.loop_core
            lb_m = self._lb_m
            lb_n = self._lb_n
            stack = inputs_embeds.new_empty((self._max_loop_blocks() + 1, num_tokens, hidden))
            stack[0].copy_(inputs_embeds)
            tau = self._log_scaling_tau(positions)
            workspace = self.allreduce_workspace
            plan = [(False, False)] * 2
            if workspace is not None and conv_metadata(self.layers[0].conv_state) is not None:
                plan = workspace.plan(num_tokens)

            # Aligned pass indices: 'tail' (j=m-n+k) or 'anchored' (k=0 -> Pass 0, k>=1 -> m-n+k)
            aligned_passes = _aligned_pass_indices(lb_m, lb_n, getattr(self, "_lb_pass_pairing", "tail"))
            # (layer_id, kv_conv_pass_idx, is_looped_pass)
            visits = [(i, 0, False) for i in range(core.start)]
            for k, p_slot in enumerate(aligned_passes):
                visits += [(i, p_slot, k > 0) for i in core]
            visits += [(i, 0, False) for i in range(core.stop, len(self.layers))]

            # Swap AttnRes / message_queries references for decode (static GPU buffers)
            orig_ar = self.attn_res
            has_msgq = "message_queries" in self._buffers
            orig_msgq = self._buffers["message_queries"] if has_msgq else None
            if hasattr(self, "_lb_attn_res_dec"):
                self._modules["attn_res"] = self._lb_attn_res_dec
            if "_lb_message_queries_dec" in self._buffers:
                self._buffers["message_queries"] = self._buffers["_lb_message_queries_dec"]

            try:
                aux_hidden_states = []
                num_blocks = 0
                inputs = bank = prelude_blocks = prelude_partial = prelude_dests = None
                for visit, (i, pass_idx, looped) in enumerate(visits):
                    if i == core.start and not looped:
                        prelude_blocks = num_blocks
                        prelude_partial = stack[num_blocks].clone()
                    elif i == core.start:
                        assert prelude_blocks is not None and prelude_partial is not None
                        bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()
                        num_blocks = prelude_blocks
                        stack[num_blocks].copy_(prelude_partial)
                        if prelude_dests is None:
                            query = self.attn_res.attn_queries[i - 1]
                            prelude_dests = attn_res(
                                stack[:num_blocks],
                                prelude_partial,
                                None,
                                query,
                                None,
                                0.0,
                                True,
                            )
                        inputs = prelude_dests
                    if visit in self.aux_hidden_state_layers:
                        aux_hidden_states.append(stack[num_blocks].clone())
                    if visit + 1 == len(visits):
                        next_query, next_norm = self.attn_res.output_query, self.norm
                    else:
                        next_i, _, next_looped = visits[visit + 1]
                        next_query = self.attn_res.attn_queries[next_i - 1]
                        next_norm = None if next_looped else self.layers[next_i].attn_norm
                    num_blocks, inputs = self._run_layer(
                        i,
                        pass_idx,
                        stack,
                        num_blocks,
                        inputs,
                        bank if looped else None,
                        next_query,
                        next_norm,
                        positions,
                        tau,
                        plan,
                    )
                assert inputs is not None
                out = inputs[0]
                if self.aux_hidden_state_layers:
                    return out, [*aux_hidden_states, out]
                return out
            finally:
                self._modules["attn_res"] = orig_ar
                if has_msgq:
                    self._buffers["message_queries"] = orig_msgq
                elif "message_queries" in self._buffers:
                    del self._buffers["message_queries"]
        finally:
            _state["decode_mode"] = False

    def _guarded_loop_forward(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        cap = _EXTRA["capture_phase"]
        if _EXTRA["force_m_pass"]:
            if cap == "g_fast":
                raise RuntimeError("[LoopBridge-vLLM] force_m_pass leaked True during G_fast capture!")
            prev_dm = _state["decode_mode"]
            _state["decode_mode"] = False
            try:
                return orig_loop_forward(self, positions, inputs_embeds)
            finally:
                _state["decode_mode"] = prev_dm
        if cap in ("piecewise", "g_full"):
            raise RuntimeError(f"[LoopBridge-vLLM] {cap} graph attempted n-pass LoopBridge path!")
        return _patched_loop_forward(self, positions, inputs_embeds)

    ink_loop_mod.Inkling2LoopModel.forward = _guarded_loop_forward

    # --- 2b. Patch vLLM V1 CudaGraphManager: pin PIECEWISE prefill graphs (<=512 tok) to frozen m-pass
    #         and capture shared-pool twin G_full (m-pass) FULL graphs for 1-token APC-hit prefill suffixes. ---
    try:
        from contextlib import ExitStack
        from vllm.compilation.cudagraph_pool import capture_pool
        from vllm.config.compilation import CUDAGraphMode
        from vllm.distributed.parallel_state import graph_capture
        from vllm.model_executor.offloader.base import get_offloader
        from vllm.v1.worker.gpu import cudagraph_utils as cg_mod

        orig_cg_capture = cg_mod.CudaGraphManager.capture
        orig_cg_run_full = cg_mod.CudaGraphManager.run_fullgraph
        orig_cg_run_pw = cg_mod.CudaGraphManager.run_pw_graph
        orig_cg_release = cg_mod.CudaGraphManager.release_graphs

        def _lb_cg_capture(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs", stream=None):
            def _wrapped_create(desc, warmup: bool):
                inner_fn = create_forward_fn(desc, warmup=warmup)
                if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    def _pw_fn(cg_mode):
                        saved = (
                            _EXTRA["force_m_pass"],
                            _EXTRA["capture_phase"],
                            _state["decode_mode"],
                            _state["step_is_decode"],
                        )
                        _EXTRA.update(force_m_pass=True, capture_phase="piecewise")
                        _state.update(decode_mode=False, step_is_decode=False)
                        try:
                            return inner_fn(cg_mode)
                        finally:
                            (
                                _EXTRA["force_m_pass"],
                                _EXTRA["capture_phase"],
                                _state["decode_mode"],
                                _state["step_is_decode"],
                            ) = saved
                    return _pw_fn
                if desc.cg_mode == CUDAGraphMode.FULL:
                    def _fast_fn(cg_mode):
                        saved = (_EXTRA["force_m_pass"], _EXTRA["capture_phase"], _state["step_is_decode"])
                        _EXTRA.update(force_m_pass=False, capture_phase="g_fast")
                        _state["step_is_decode"] = True
                        try:
                            return inner_fn(cg_mode)
                        finally:
                            _EXTRA["force_m_pass"], _EXTRA["capture_phase"], _state["step_is_decode"] = saved
                    return _fast_fn
                return inner_fn

            orig_cg_capture(self, _wrapped_create, progress_bar_desc=progress_bar_desc, stream=stream)
            self._lb_full_m_graphs = {}
            descs = list(self._capture_descs.get(CUDAGraphMode.FULL) or [])
            if self._max_full_descs_to_capture is not None:
                descs = descs[: self._max_full_descs_to_capture]
            if not descs:
                return
            saved = (
                _EXTRA["force_m_pass"],
                _EXTRA["capture_phase"],
                _state["decode_mode"],
                _state["step_is_decode"],
            )
            _EXTRA.update(force_m_pass=True, capture_phase="g_full")
            _state.update(decode_mode=False, step_is_decode=False)
            try:
                with graph_capture(self.device, stream) as ctx, ExitStack() as stack:
                    self.capture_stream = ctx.stream
                    if self.ubatch_runner is not None:
                        stack.callback(self.ubatch_runner.abort_pending_run)
                    for desc in descs:
                        fwd = create_forward_fn(desc, warmup=True)
                        fwd(CUDAGraphMode.NONE)
                        fwd = create_forward_fn(desc, warmup=False)
                        graph = torch.cuda.CUDAGraph()
                        get_offloader().sync_prev_onload()
                        with (
                            capture_pool(self.pool, self.vllm_config) as pool,
                            torch.cuda.graph(graph, pool, stream=self._capture_stream(desc)),
                        ):
                            fwd(CUDAGraphMode.FULL)
                            get_offloader().join_after_forward()
                        self._lb_full_m_graphs[desc] = graph
            finally:
                (
                    _EXTRA["force_m_pass"],
                    _EXTRA["capture_phase"],
                    _state["decode_mode"],
                    _state["step_is_decode"],
                ) = saved

        def _lb_cg_run_full(self, desc):
            if _EXTRA["force_m_pass"]:
                if _state["decode_mode"] is not False:
                    raise RuntimeError(
                        "[LoopBridge-vLLM] decode_mode must be False during twin m-pass G_full replay!"
                    )
                if desc not in self._lb_full_m_graphs:
                    raise RuntimeError(
                        f"[LoopBridge-vLLM] Missing twin m-pass G_full graph for descriptor {desc!r}!"
                    )
                get_offloader().sync_prev_onload()
                self._lb_full_m_graphs[desc].replay()
                return
            return orig_cg_run_full(self, desc)

        def _lb_cg_run_pw(self, model, model_inputs):
            if _state["scheduler_active"] and not (_EXTRA["force_m_pass"] and not _state["decode_mode"]):
                raise RuntimeError(
                    "[LoopBridge-vLLM] PIECEWISE graph replay requires prefill force_m_pass=True and decode_mode=False!"
                )
            prev_dm = _state["decode_mode"]
            _state["decode_mode"] = False
            try:
                return orig_cg_run_pw(self, model, model_inputs)
            finally:
                _state["decode_mode"] = prev_dm

        def _lb_cg_release(self):
            if hasattr(self, "_lb_full_m_graphs"):
                self._lb_full_m_graphs.clear()
            return orig_cg_release(self)

        cg_mod.CudaGraphManager.capture = _lb_cg_capture
        cg_mod.CudaGraphManager.run_fullgraph = _lb_cg_run_full
        cg_mod.CudaGraphManager.run_pw_graph = _lb_cg_run_pw
        cg_mod.CudaGraphManager.release_graphs = _lb_cg_release
    except Exception as exc:
        if os.environ.get("LOOPBRIDGE_ALLOW_UNPATCHED_CG") == "1":
            print(f"[LoopBridge-vLLM] WARNING: CudaGraphManager PIECEWISE/G_full patch skipped ({exc})", flush=True)
        else:
            raise RuntimeError(
                "[LoopBridge-vLLM] Failed to install mandatory CudaGraphManager PIECEWISE/G_full prefill guard "
                "(set LOOPBRIDGE_ALLOW_UNPATCHED_CG=1 only when running with --enforce-eager)."
            ) from exc

    # --- 3. Patch vLLM V1 Scheduler & KVCacheCoordinator for strict phase separation ---
    # Guarantees decode tokens NEVER co-batch with prefill tokens (eliminating stale pass-0/1 KV holes
    # and enabling 100% pure-decode CUDA Graph replay at any concurrency B=1..128).
    # Across all multi-turn policies (`reprefill`, `d0`, `suffix_fold`, `inc_clean`), every prefill chunk runs m
    # passes identically under both CUDA graphs and `--enforce-eager`, while decode steps run pure n-pass CUDA graphs:
    #   - `reprefill`   (APC off): full m-pass prefill + fold [0..plen] on every turn.
    #   - `d0`          (APC on) : Turn-0 folds [0..plen]; Turn t>=1 writes unfolded m-pass KV on [n_comp..plen].
    #   - `suffix_fold` (APC on) : Turn-0 folds [0..plen]; Turn t>=1 folds block-aligned new blocks [n_comp..plen].
    #   - `inc_clean`   (APC on) : Policy I-clean (0 extra VRAM) — NEVER caches shallow n-pass decode blocks in APC;
    #                              only caches full m-pass prefill blocks <= (num_prompt_tokens // lcm_bs) * lcm_bs,
    #                              so Turn t+1 hits 100% clean m-pass prefix [0..clean_cap), recomputes ONLY
    #                              [clean_cap..plen_{t+1}) (<=63 tail + prev assistant + new tool obs) at full m passes,
    #                              and applies suffix-only KV fold ONCE on [clean_cap..plen_{t+1}).
    #   - `inc_exact`   (APC on) : Policy I-exact (Global-3 Dual-View Shadow) — keeps raw m-pass APC prefix blocks
    #                              untouched and writes mapped Global-3 prompt KV into static decode shadow buffers.
    if mt_policy in ("inc_clean", "inc_exact"):
        import math
        from vllm.v1.core import kv_cache_coordinator as kv_coord_mod

        orig_coord_cache = kv_coord_mod.KVCacheCoordinator.cache_blocks

        def _patched_coord_cache(self, request, num_computed_tokens: int) -> None:
            plen = int(request.num_prompt_tokens)
            # Cache strictly ONCE at exact m-pass prefill completion (never mid-chunk < plen, never during decode > plen)
            if int(num_computed_tokens) != plen:
                return
            lcm_bs = 1
            for mgr in self.single_type_managers:
                lcm_bs = math.lcm(lcm_bs, int(mgr.block_size))
            clean_cap = (plen // lcm_bs) * lcm_bs
            return orig_coord_cache(self, request, clean_cap)

        kv_coord_mod.KVCacheCoordinator.cache_blocks = _patched_coord_cache
        # Also block decode-crossed boundary caching on request free (e.g. Mamba/SConv cache_blocks_on_free),
        # which would otherwise cache shallow n-pass decode states (and uninitialized skipped-pass states for n<m).
        from vllm.v1.core import single_type_kv_cache_manager as st_mgr_mod
        def _disable_on_free(cls):
            if "cache_blocks_on_free" in cls.__dict__:
                cls.cache_blocks_on_free = lambda self, request: None
            for sub in cls.__subclasses__():
                _disable_on_free(sub)
        _disable_on_free(st_mgr_mod.SingleTypeKVCacheManager)
        mode_desc = (
            "Policy I-exact (Global-3 Dual-View Shadow: untouched raw prefill KV + clean-boundary APC)"
            if mt_policy == "inc_exact"
            else "Policy I-clean (clean-boundary APC: caching only full m-pass prefill blocks + suffix KV fold)"
        )
        print(f"[LoopBridge-vLLM] Active {mode_desc}", flush=True)

    from vllm.v1.core.sched import scheduler as sched_mod

    orig_schedule = sched_mod.Scheduler.schedule

    def _patched_schedule(self, throttle_prefills: bool = False):
        _state["scheduler_active"] = True

        def _is_prefill_req(r) -> bool:
            if getattr(r, "is_prefill_chunk", False):
                return True
            num_comp = getattr(r, "num_computed_tokens", None)
            num_prompt = getattr(r, "num_prompt_tokens", None)
            if num_comp is not None and num_prompt is not None and num_comp < num_prompt:
                return True
            num_toks = getattr(r, "num_tokens", None)
            return num_toks is not None and num_comp is not None and (num_toks - num_comp) > 1

        dec_reqs = [r for r in self.running if not _is_prefill_req(r)]
        pre_reqs = [r for r in self.running if _is_prefill_req(r)]
        has_waiting = bool(self.waiting)
        free_slots = self.max_num_running_reqs - len(dec_reqs)

        # Prefer a pure-prefill step whenever new prompts wait and capacity exists (or a prefill chunk is active)
        newly_started = pre_reqs
        if pre_reqs or (has_waiting and free_slots > 0 and not throttle_prefills):
            saved_max = self.max_num_running_reqs
            self.running = pre_reqs
            self.max_num_running_reqs = max(len(pre_reqs), free_slots)
            try:
                out = orig_schedule(self, throttle_prefills=False)
                newly_started = self.running
            finally:
                self.running = dec_reqs + newly_started
                self.max_num_running_reqs = saved_max
            if out.total_num_scheduled_tokens > 0 or not dec_reqs:
                return out
            # Waiting prompt couldn't fit free KV blocks right now -> run pure-decode to free blocks

        if not dec_reqs:
            return orig_schedule(self, throttle_prefills=throttle_prefills)

        # Pure-decode step: hide waiting queues & active prefill chunks without mutating max_num_running_reqs
        saved_waiting = self.waiting
        saved_kv_hold = self.kv_holding_waiting
        saved_async_kv = self.async_kv_waiting
        self.waiting = sched_mod.create_request_queue(self.policy)
        self.kv_holding_waiting = sched_mod.create_request_queue(self.policy)
        self.async_kv_waiting = sched_mod.create_request_queue(self.policy)
        self.running = dec_reqs
        remaining_dec = dec_reqs
        try:
            out = orig_schedule(self, throttle_prefills=True)
            remaining_dec = self.running
            return out
        finally:
            # Merge any preempted dec_reqs back into the real waiting queue in original order
            if self.waiting:
                saved_waiting.prepend_requests(self.waiting)
            self.waiting = saved_waiting
            self.kv_holding_waiting = saved_kv_hold
            self.async_kv_waiting = saved_async_kv
            self.running = remaining_dec + newly_started

    sched_mod.Scheduler.schedule = _patched_schedule

    # --- 4. Patch GPUModelRunner.execute_model for exact chunked-prefill KV folding & decode CG dispatch ---
    from vllm.v1.worker.gpu import model_runner as mr_mod

    orig_execute_model = mr_mod.GPUModelRunner.execute_model

    def _patched_execute_model(
        self,
        scheduler_output,
        intermediate_tensors=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ):
        if not hasattr(self, "_lb_req_prompt_len"):
            self._lb_req_prompt_len = {}
            self._lb_req_computed = {}
            self._lb_req_should_fold = {}
            self._lb_req_fold_start = {}
            self._lb_layer_to_gid = None
            self._lb_shadows_init = False

        # Policy I-exact: allocate static Global-3 Decode Shadow buffers ONCE right after vLLM allocates
        # KV cache and BEFORE decode CUDA Graph capture so CUDA Graphs bind directly to static shadow pointers.
        if mt_policy == "inc_exact" and (not is_profile) and (not self._lb_shadows_init):
            inner_m = getattr(self.model, "model", self.model)
            kv_b = getattr(inner_m, "_lb_kv_bundle", None)
            if kv_b is not None:
                sample_lid = (kv_b["loop_layers"] or kv_b["post_layers"])[0]
                _, sample_pc = orig_pass_cache(inner_m.layers[sample_lid].attn, 0)
                if sample_pc.numel() > 0:
                    paired_p = _aligned_pass_indices(
                        inner_m._lb_m, inner_m._lb_n, getattr(inner_m, "_lb_pass_pairing", "tail")
                    )
                    sh_bytes = 0
                    n_bufs = 0
                    for lid in kv_b["loop_layers"]:
                        attn_m = inner_m.layers[lid].attn
                        attn_m._lb_shadow_caches = {}
                        for j in paired_p:
                            _, raw_pc = orig_pass_cache(attn_m, j)
                            if raw_pc.numel() > 0:
                                sh = torch.empty_like(raw_pc)
                                attn_m._lb_shadow_caches[j] = sh
                                sh_bytes += sh.numel() * sh.element_size()
                                n_bufs += 1
                    for lid in kv_b["post_layers"]:
                        attn_m = inner_m.layers[lid].attn
                        attn_m._lb_shadow_caches = {}
                        _, raw_pc = orig_pass_cache(attn_m, 0)
                        if raw_pc.numel() > 0:
                            sh = torch.empty_like(raw_pc)
                            attn_m._lb_shadow_caches[0] = sh
                            sh_bytes += sh.numel() * sh.element_size()
                            n_bufs += 1
                    seen_ptrs = set()
                    tot_kv_bytes = 0
                    for lyr in inner_m.layers:
                        a_m = lyr.attn
                        if a_m.kv_cache.numel() > 0:
                            ptr = a_m.kv_cache.data_ptr()
                            if ptr not in seen_ptrs:
                                seen_ptrs.add(ptr)
                                tot_kv_bytes += a_m.kv_cache.numel() * a_m.kv_cache.element_size()
                        for pc_mod in getattr(a_m, "pass_caches", []):
                            if pc_mod.kv_cache.numel() > 0:
                                ptr = pc_mod.kv_cache.data_ptr()
                                if ptr not in seen_ptrs:
                                    seen_ptrs.add(ptr)
                                    tot_kv_bytes += pc_mod.kv_cache.numel() * pc_mod.kv_cache.element_size()
                    pct = 100.0 * sh_bytes / max(1, tot_kv_bytes)
                    print(
                        f"[LoopBridge-vLLM] Policy I-exact Global-3 Shadow allocated: "
                        f"{sh_bytes / (1024**3):.2f} GiB ({pct:.1f}% of {tot_kv_bytes / (1024**3):.2f} GiB unique physical raw KV cache, "
                        f"{n_bufs} global pass buffers across layers {kv_b['loop_layers'] + kv_b['post_layers']})",
                        flush=True,
                    )
                    self._lb_shadows_init = True
            else:
                self._lb_shadows_init = True

        completed_prefills: list[tuple[str, int, int]] = []
        step_force_m = False
        if dummy_run:
            # Preserve PIECEWISE / G_full / G_fast capture pins (vLLM builds 1-tok/req dummy batches for PIECEWISE!)
            if _EXTRA["capture_phase"] in ("piecewise", "g_full"):
                step_is_decode = False
                step_force_m = True
            elif _EXTRA["capture_phase"] == "g_fast":
                step_is_decode = True
                step_force_m = False
            else:
                max_q = max(scheduler_output.num_scheduled_tokens.values(), default=0)
                # Decode CUDA graph capture runs dummy_run with uniform 1 token/req and prepared attn metadata
                step_is_decode = (not is_profile) and (not skip_attn_for_dummy_run) and (max_q == 1)
                step_force_m = _EXTRA["force_m_pass"]
        else:
            for rid in scheduler_output.finished_req_ids:
                self._lb_req_prompt_len.pop(rid, None)
                self._lb_req_computed.pop(rid, None)
                self._lb_req_should_fold.pop(rid, None)
                self._lb_req_fold_start.pop(rid, None)
            for new_req in scheduler_output.scheduled_new_reqs:
                rid = new_req.req_id
                n_comp = int(new_req.num_computed_tokens)
                self._lb_req_prompt_len[rid] = len(new_req.prompt_token_ids)
                self._lb_req_computed[rid] = n_comp
                # Policy behaviors on multi-turn APC hits (n_comp > 0):
                #   'reprefill'  : APC off (n_comp==0); full m-pass prefill + fold [0..plen] every turn.
                #   'd0'         : APC on; Turn-0 folds [0..plen], follow-ups run incremental m-pass prefill
                #                  over [n_comp..plen] without re-folding (zero dual-KV overhead; eager == CG).
                #   'suffix_fold': APC on; incremental m-pass prefill over [n_comp..plen] + suffix-only KV fold
                #                  strictly on newly uncached blocks [n_comp..plen] (never mutates cached prefix).
                if mt_policy == "d0":
                    self._lb_req_should_fold[rid] = (n_comp == 0)
                    self._lb_req_fold_start[rid] = 0
                elif mt_policy in ("suffix_fold", "inc_clean", "inc_exact"):
                    self._lb_req_should_fold[rid] = True
                    self._lb_req_fold_start[rid] = n_comp
                else:
                    self._lb_req_should_fold[rid] = True
                    self._lb_req_fold_start[rid] = 0
            resumed_rids: set[str] = set()
            # Handle preempted requests resumed by vLLM V1 scheduler (preserving APC-hit prefix counts).
            # Routing resumed requests through the m-pass prefill step (against untouched raw KV) and folding
            # into shadow KV AFTER orig_execute_model ensures self.block_tables holds the newly allocated blocks
            # and prevents mixed prefill+decode batches when co-scheduled with waiting prompts.
            cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
            if cached is not None:
                resumed = getattr(cached, "resumed_from_preemption", None)
                req_ids = getattr(cached, "req_ids", None)
                cached_n_comp = getattr(cached, "num_computed_tokens", None)
                if resumed and req_ids:
                    for idx_r, (rid, is_res) in enumerate(zip(req_ids, resumed)):
                        if is_res and rid in self._lb_req_computed:
                            actual_c = 0
                            if cached_n_comp is not None and idx_r < len(cached_n_comp):
                                actual_c = int(cached_n_comp[idx_r])
                            else:
                                req_idx = self.req_states.req_id_to_index.get(rid)
                                ncomp_cpu = getattr(self.req_states, "num_computed_tokens_cpu", None)
                                if req_idx is not None and ncomp_cpu is not None and req_idx < len(ncomp_cpu):
                                    actual_c = int(ncomp_cpu[req_idx])
                            self._lb_req_computed[rid] = actual_c
                            self._lb_req_should_fold[rid] = True
                            # Under inc_exact, fold writes to private shadow KV so folding [0..new_c) post-step is safe;
                            # under in-place policies (inc_clean/suffix_fold), only fold uncached suffix [actual_c..plen].
                            self._lb_req_fold_start[rid] = 0 if mt_policy == "inc_exact" else actual_c
                            resumed_rids.add(rid)

            any_prefill = False
            any_decode = False
            for rid, n_sched in scheduler_output.num_scheduled_tokens.items():
                plen = self._lb_req_prompt_len.get(rid)
                prev_c = self._lb_req_computed.get(rid, 0)
                n_s = int(n_sched)
                if (plen is not None and prev_c < plen) or n_s > 1 or (rid in resumed_rids):
                    any_prefill = True
                    new_c = prev_c + n_s
                    self._lb_req_computed[rid] = new_c
                    if plen is not None and new_c >= plen:
                        if self._lb_req_should_fold.get(rid, True):
                            fold_end = new_c if mt_policy == "inc_exact" else plen
                            completed_prefills.append((rid, self._lb_req_fold_start.get(rid, 0), fold_end))
                            self._lb_req_should_fold[rid] = False
                        elif mt_policy == "inc_exact" and prev_c >= plen:
                            # Multi-chunk preemption-resume recompute past plen: fold newly recomputed range into shadow KV
                            completed_prefills.append((rid, prev_c, new_c))
                else:
                    any_decode = True
                    if rid in self._lb_req_computed:
                        self._lb_req_computed[rid] = prev_c + n_s
            if any_prefill and any_decode and _state["scheduler_active"]:
                raise RuntimeError(
                    "[LoopBridge-vLLM] Unexpected mixed prefill+decode batch in execute_model! "
                    "Pure-phase scheduler separation must be active."
                )
            # Every prefill chunk (incl. <=512 PIECEWISE & 1-tok APC-hit FULL) runs frozen m passes; decode runs n
            step_is_decode = any_decode and (not any_prefill)
            step_force_m = any_prefill

        prev_flag = _state["step_is_decode"]
        prev_force = _EXTRA["force_m_pass"]
        prev_dm = _state["decode_mode"]
        _state["step_is_decode"] = step_is_decode
        _EXTRA["force_m_pass"] = step_force_m
        if step_force_m:
            _state["decode_mode"] = False
        try:
            ret = orig_execute_model(
                self,
                scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                randomize_inputs=randomize_inputs,
            )
        finally:
            _state["step_is_decode"] = prev_flag
            _EXTRA["force_m_pass"] = prev_force
            _state["decode_mode"] = prev_dm

        if completed_prefills and not dummy_run:
            # Unwrap Inkling2LoopModel from Inkling2LoopForConditionalGeneration
            inner = getattr(self.model, "model", self.model)
            kv_bundle = getattr(inner, "_lb_kv_bundle", None)
            if kv_bundle is not None:
                if self._lb_layer_to_gid is None:
                    l2g = {}
                    for gid, grp in enumerate(self.kv_cache_config.kv_cache_groups):
                        for lname in grp.layer_names:
                            l2g[lname] = gid
                    self._lb_layer_to_gid = l2g
                for rid, fstart, plen in completed_prefills:
                    req_idx = self.req_states.req_id_to_index.get(rid)
                    if req_idx is not None:
                        _fold_request_kv_maps(
                            inner,
                            kv_bundle,
                            inner._lb_m,
                            inner._lb_n,
                            self.block_tables,
                            self._lb_layer_to_gid,
                            req_idx,
                            plen,
                            pass_pairing=getattr(inner, "_lb_pass_pairing", "tail"),
                            start_pos=fstart,
                            write_to_shadow=(mt_policy == "inc_exact"),
                        )
        return ret

    mr_mod.GPUModelRunner.execute_model = _patched_execute_model
    _INSTALLED = True


def ensure_pth_hook(venv_site_packages: Path, repo_root: Path) -> Path:
    """Install a zero-overhead .pth hook in vLLM's venv that activates ONLY when LOOPBRIDGE_VLLM_CFG is set."""
    pth = venv_site_packages / "zzz_loopbridge_vllm.pth"
    code = (
        f"import os, sys; "
        f"(sys.path.insert(0, {str(repo_root)!r}) if {str(repo_root)!r} not in sys.path else None); "
        f"(__import__('inkling.vllm_loopbridge', fromlist=['install_vllm_patch']).install_vllm_patch() "
        f"if os.environ.get('LOOPBRIDGE_VLLM_CFG') else None)\n"
    )
    pth.write_text(code)
    return pth


def ensure_sitecustomize_bootstrap(repo_root: Path) -> Path:
    """Create a portable sitecustomize.py bootstrap dir injected onto PYTHONPATH by `serve`.

    Guarantees `install_vllm_patch()` activates automatically inside both the vLLM API server and
    spawned V1 EngineCore subprocesses whenever `LOOPBRIDGE_VLLM_CFG` is set, preventing silent
    fallback to unpatched vanilla vLLM on fresh environments without `install-hook`.
    """
    import hashlib
    repo_str = str(repo_root.resolve())
    repo_tag = hashlib.sha256(repo_str.encode("utf-8")).hexdigest()[:8]
    hook_dir = Path(tempfile.gettempdir()) / f"lb_vllm_sitehook_{os.getuid()}_{repo_tag}"
    hook_dir.mkdir(parents=True, exist_ok=True)
    sc_path = hook_dir / "sitecustomize.py"
    code = (
        "import importlib.util, os, sys, traceback\n"
        f"_LB_REPO = {repo_str!r}\n"
        "if _LB_REPO not in sys.path:\n"
        "    sys.path.insert(0, _LB_REPO)\n"
        "if os.environ.get('LOOPBRIDGE_VLLM_CFG'):\n"
        "    try:\n"
        "        from inkling.vllm_loopbridge import install_vllm_patch\n"
        "        install_vllm_patch()\n"
        "        print(f\"[LoopBridge-vLLM] sitecustomize patch active (pid={os.getpid()})\", flush=True)\n"
        "    except Exception:\n"
        "        traceback.print_exc()\n"
        "        sys.stderr.write('[LoopBridge-vLLM] FATAL: failed to install vLLM monkey-patch; aborting.\\n')\n"
        "        sys.stderr.flush()\n"
        "        raise SystemExit(1)\n"
        "# Chain any downstream sitecustomize.py on sys.path\n"
        "_this = os.path.abspath(__file__)\n"
        "for _p in list(sys.path):\n"
        "    _cand = os.path.join(_p, 'sitecustomize.py')\n"
        "    if os.path.isfile(_cand) and os.path.abspath(_cand) != _this:\n"
        "        _spec = importlib.util.spec_from_file_location('_lb_chained_sitecustomize', _cand)\n"
        "        if _spec and _spec.loader:\n"
        "            _mod = importlib.util.module_from_spec(_spec)\n"
        "            _spec.loader.exec_module(_mod)\n"
        "        break\n"
    )
    if not sc_path.exists() or sc_path.read_text() != code:
        fd, tmp_name = tempfile.mkstemp(prefix=".sitecustomize.", suffix=".tmp", dir=str(hook_dir))
        try:
            with os.fdopen(fd, "w") as fh:
                fh.write(code)
            os.replace(tmp_name, sc_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return hook_dir


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_hook = sub.add_parser("install-hook", help="Install conditional .pth hook into vLLM venv (optional; `serve` auto-bootstraps)")
    p_hook.add_argument("--venv", type=Path, default=Path(sys.prefix))
    p_hook.add_argument("--repo", type=Path, default=repo_root)

    p_srv = sub.add_parser("serve", help="Launch official vLLM server with LoopBridge/Distilled active")
    p_srv.add_argument("--model", required=True)
    p_srv.add_argument("--mode", choices=("training_free", "loopbridge", "distilled"), required=True)
    p_srv.add_argument("--m", type=int, default=3)
    p_srv.add_argument("--n", type=int, default=1)
    p_srv.add_argument("--checkpoint", default=None)
    p_srv.add_argument("--pass-pairing", choices=("tail", "anchored"), default=None,
                       help="Override pass pairing (defaults to checkpoint system_config or 'tail')")
    p_srv.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=None,
                       help="Enable/disable vLLM Automatic Prefix Caching (APC); defaults to on for multi-turn APC policies and off for 'reprefill'")
    p_srv.add_argument("--multi-turn-policy", choices=("reprefill", "d0", "suffix_fold", "inc_clean", "inc_exact"), default="reprefill",
                       help="Multi-turn policy: 'reprefill' (full m-pass re-prefill, APC off), 'd0' (Turn-0 fold + APC incremental), 'suffix_fold' (APC incremental + suffix-only fold), 'inc_clean' (clean-boundary APC + in-place suffix fold), or 'inc_exact' (Policy I-exact: Global-3 Dual-View Shadow + clean-boundary APC, keeping raw m-pass prefix caches untouched at O(T) APC speed)")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--max-model-len", type=int, default=196608)
    p_srv.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p_srv.add_argument("--no-auto-cap-gpu-util", action="store_true",
                       help="Disable automatic gpu_memory_utilization reduction for Policy I-exact shadow KV buffers")
    p_srv.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])

    args = parser.parse_args()
    if args.cmd == "install-hook":
        sp_candidates = list(args.venv.glob("lib*/python*/site-packages")) + list(args.venv.glob("lib*/python*/dist-packages"))
        if not sp_candidates:
            raise FileNotFoundError(f"Could not locate site-packages or dist-packages under {args.venv}")
        pth = ensure_pth_hook(sp_candidates[0], args.repo)
        print(f"Installed hook: {pth}")
        return

    if args.m < args.n:
        raise ValueError(f"LoopBridge requires m >= n (got m={args.m}, n={args.n})")
    if args.mode in ("loopbridge", "distilled"):
        if not args.checkpoint:
            raise ValueError(f"mode='{args.mode}' requires --checkpoint (use --mode training_free for unadapted baselines)")
        if not Path(args.checkpoint).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.mode == "distilled" and args.m != args.n:
        raise ValueError(f"mode='distilled' requires symmetric m == n (got m={args.m}, n={args.n})")
    if args.mode == "distilled":
        # Distilled folds weights in-place (zero shadow KV buffers; safe with APC and full gpu_memory_utilization)
        use_apc = True if args.enable_prefix_caching is None else bool(args.enable_prefix_caching)
        gpu_util = args.gpu_memory_utilization
    else:
        if args.multi_turn_policy == "reprefill" and args.enable_prefix_caching:
            print(
                "[LoopBridge-vLLM] WARNING: --enable-prefix-caching is incompatible with --multi-turn-policy reprefill "
                "(in-place folding would mutate shared APC blocks); disabling APC. Use --multi-turn-policy inc_exact for APC.",
                flush=True,
            )
        if args.multi_turn_policy == "reprefill":
            use_apc = False
        elif args.enable_prefix_caching is not None:
            use_apc = bool(args.enable_prefix_caching)
        else:
            use_apc = args.multi_turn_policy in ("d0", "suffix_fold", "inc_clean", "inc_exact")
        # Policy I-exact disables extensible-kv-cache virtual over-reservation and sizes gpu_util for
        # exact physical shadow allocation: (2n+1) Global shadow buffers out of ~(2m+2) KV pool units.
        if args.multi_turn_policy == "inc_exact" and args.checkpoint is not None and not args.no_auto_cap_gpu_util:
            total_gib = 80.0
            if torch.cuda.is_available():
                try:
                    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                except Exception:
                    print("[LoopBridge-vLLM] WARNING: failed to query GPU VRAM; assuming 80 GiB for auto-cap.", flush=True)
            weight_gib = 23.0
            model_dir = Path(args.model)
            if model_dir.is_dir():
                st_bytes = sum(p.stat().st_size for p in model_dir.glob("*.safetensors"))
                if st_bytes > 0:
                    weight_gib = st_bytes / (1024**3) + 2.0
            kv_map_layers = "global"
            try:
                ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
                if isinstance(ckpt_meta, dict):
                    kv_map_layers = ckpt_meta.get("system_config", {}).get("kv_map_layers", "global")
            except Exception:
                pass
            weight_frac = min(0.75, weight_gib / max(total_gib, 32.0))
            target_frac = 0.82 if total_gib >= 160.0 else 0.88
            ratio = (2 * args.n + 1) / (2 * args.m + 2) if kv_map_layers == "global" else (args.n / max(args.m, 1))
            safe_util = round(weight_frac + max(0.05, target_frac - weight_frac) / (1.0 + ratio), 2)
            gpu_util = min(args.gpu_memory_utilization, safe_util)
        else:
            gpu_util = args.gpu_memory_utilization
    cfg = {
        "mode": args.mode,
        "m": args.m,
        "n": args.n,
        "checkpoint": args.checkpoint,
        "pass_pairing": args.pass_pairing,
        "multi_turn_policy": args.multi_turn_policy,
    }
    cfg_file = Path(tempfile.gettempdir()) / f"lb_vllm_{os.getuid()}_{os.getpid()}_{args.mode}_{args.m}_{args.n}_{args.multi_turn_policy}_{args.port}.json"
    cfg_file.write_text(json.dumps(cfg, indent=2) + "\n")

    hook_dir = ensure_sitecustomize_bootstrap(repo_root)
    env = os.environ.copy()
    env["LOOPBRIDGE_VLLM_CFG"] = str(cfg_file)
    prev_pypath = env.get("PYTHONPATH", "")
    py_parts = [str(hook_dir), str(repo_root)] + ([prev_pypath] if prev_pypath else [])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)

    vllm_bin = os.environ.get("VLLM_BIN") or shutil.which("vllm") or str(Path(sys.executable).parent / "vllm")
    cmd = [
        vllm_bin,
        "serve",
        args.model,
        "--tensor-parallel-size",
        "1",
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(gpu_util),
    ]
    extra = list(args.extra_args or [])
    if "--hf-overrides" not in extra:
        raw_cfg = None
        cfg_json_p = Path(args.model) / "config.json"
        if cfg_json_p.exists():
            try:
                raw_cfg = json.loads(cfg_json_p.read_text())
            except Exception:
                raw_cfg = None
        else:
            try:
                from huggingface_hub import hf_hub_download

                cfg_dl = hf_hub_download(repo_id=args.model, filename="config.json")
                raw_cfg = json.loads(Path(cfg_dl).read_text())
            except Exception:
                raw_cfg = None
        tc = raw_cfg.get("text_config", raw_cfg) if isinstance(raw_cfg, dict) else {}
        loop_cfg = tc.get("loop_config") if isinstance(tc, dict) else None
        native_passes = (
            tc.get("loop_num_passes")
            if isinstance(tc, dict) and tc.get("loop_num_passes") is not None
            else (loop_cfg.get("num_passes", 3) if isinstance(loop_cfg, dict) else 3)
        )
        passes = args.n if args.mode == "distilled" else args.m
        if args.mode == "distilled" or passes != native_passes:
            tc_override: dict = {"loop_num_passes": passes}
            if isinstance(loop_cfg, dict):
                lc_copy = dict(loop_cfg)
                if "num_passes" in lc_copy and not lc_copy.get("is_varloop"):
                    lc_copy["num_passes"] = passes
                tc_override["loop_config"] = lc_copy
            has_text_cfg = isinstance(raw_cfg, dict) and "text_config" in raw_cfg
            overrides = json.dumps({"text_config": tc_override} if has_text_cfg else tc_override)
            cmd += ["--hf-overrides", overrides]
    cmd += ["--enable-prefix-caching" if use_apc else "--no-enable-prefix-caching"]
    if "--max-num-batched-tokens" not in extra:
        cmd += ["--max-num-batched-tokens", "16384"]
    if args.mode != "distilled" and args.multi_turn_policy == "inc_exact" and "--no-enable-extensible-kv-cache" not in extra:
        cmd += ["--no-enable-extensible-kv-cache"]
    if extra:
        cmd += extra

    print(f"[LoopBridge-vLLM] Exec: {' '.join(cmd)}", flush=True)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
