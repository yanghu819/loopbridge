"""Dual-Graph Zero-Overhead Turn-Adaptive LoopBridge wrapper for vLLM V1.

Builds cleanly on top of upstream `inkling.vllm_loopbridge` (`Policy I-exact`) without modifying
upstream files:
  - Physical KV cache ALWAYS retains untouched raw m-pass prefill KV (`Policy I-exact`).
  - Global-3 shadow buffers hold folded KV for fast n-pass LoopBridge decode (`G_fast`).
  - At startup, captures BOTH FULL CUDA graphs sharing the same memory pool:
      * `G_fast` (n-pass LoopBridge + LoRA, reading shadow KV)
      * `G_full` (exact m-pass teacher, reading untouched raw m-pass KV)
  - Scheduler enforces 3-phase pure separation (`prefill`, `dec_fast`, `dec_full`) with fair
    round-robin alternation between `dec_fast` (`prompt_tokens < threshold`) and `dec_full`
    (`prompt_tokens >= threshold`).
  - Exact boundary guarantees:
      * `threshold <= 0`      -> 100% bit-exact m-pass teacher (`Original 4/4`).
      * `threshold >= 10^9`   -> 100% bit-exact n-pass LoopBridge (`LB 4/1`).
      * `0 < threshold < max` -> Zero-reprefill, zero-KV-drift per-turn depth switching!
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

_ADAPTIVE_INSTALLED = False
_ADAPTIVE_STATE: dict[str, Any] = {
    "force_full_decode": False,
    "threshold": None,
    "capture_phase": None,  # None | "piecewise" | "g_fast" | "g_full"
    "cap_pw_base_calls": 0,
    "cap_fast_lb_calls": 0,
    "cap_full_base_calls": 0,
    "fast_toks": 0,
    "full_toks": 0,
    "fast_steps": 0,
    "full_steps": 0,
    "next_log_toks": 2000,
}


def partition_decode_requests(
    dec_reqs: list[Any],
    threshold: int,
    rr_full: bool,
) -> tuple[list[Any], list[Any], bool]:
    """Partition running decode requests into pure fast (`< T`) vs pure full (`>= T`) cohorts.

    Returns `(chosen_reqs, deferred_reqs, next_rr_full)`.
    """
    if not dec_reqs:
        return [], [], rr_full
    dec_fast = [r for r in dec_reqs if int(r.num_prompt_tokens) < threshold]
    dec_full = [r for r in dec_reqs if int(r.num_prompt_tokens) >= threshold]
    if dec_fast and dec_full:
        next_rr = not rr_full
        if next_rr:
            return dec_full, dec_fast, next_rr
        return dec_fast, dec_full, next_rr
    return (dec_full or dec_fast), [], rr_full


def classify_decode_batch(prompt_lens: list[int], threshold: int) -> bool:
    """Return True if batch is pure full-depth (`>= T`), False if pure fast (`< T`), else raise."""
    if not prompt_lens:
        return False
    n_full = sum(1 for p in prompt_lens if int(p) >= threshold)
    n_fast = len(prompt_lens) - n_full
    if n_full > 0 and n_fast > 0:
        raise RuntimeError(
            f"[LoopBridge-Adaptive] Mixed fast+full decode batch detected! "
            f"prompt_lens={prompt_lens}, threshold={threshold}"
        )
    return n_full > 0


def install_adaptive_vllm_patch() -> None:
    """Install LoopBridge + Dual-Graph Turn-Adaptive patches inside vLLM API & EngineCore processes."""
    global _ADAPTIVE_INSTALLED
    if _ADAPTIVE_INSTALLED:
        return
    adapt_cfg_path = os.environ.get("LOOPBRIDGE_ADAPTIVE_CFG")
    if not adapt_cfg_path:
        return
    adapt_cfg = json.loads(Path(adapt_cfg_path).read_text(encoding="utf-8"))
    threshold = int(adapt_cfg["adaptive_ctx_threshold"])
    _ADAPTIVE_STATE["threshold"] = threshold

    import torch
    from vllm.compilation.counter import compilation_counter
    from vllm.compilation.cudagraph_pool import capture_pool
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.parallel_state import graph_capture
    from vllm.model_executor.offloader.base import get_offloader
    from vllm.models.inkling2.nvidia import loop as ink_loop_mod
    from vllm.v1.core.sched import scheduler as sched_mod
    from vllm.v1.worker.gpu import cudagraph_utils as cg_mod
    from vllm.v1.worker.gpu import model_runner as mr_mod

    # Save pristine upstream hooks BEFORE `vllm_loopbridge.install_vllm_patch()` wraps them
    base_orig_loop_forward = ink_loop_mod.Inkling2LoopModel.forward
    base_orig_schedule = sched_mod.Scheduler.schedule
    base_orig_cg_capture = cg_mod.CudaGraphManager.capture
    base_orig_cg_run_full = cg_mod.CudaGraphManager.run_fullgraph
    base_orig_cg_run_pw = cg_mod.CudaGraphManager.run_pw_graph
    base_orig_cg_release = cg_mod.CudaGraphManager.release_graphs

    from inkling import vllm_loopbridge as lb_mod
    from inkling.vllm_loopbridge import install_vllm_patch

    install_vllm_patch()

    # Optional sub-microsecond CUDA Event timing hook (zero overhead when env var is unset)
    cuda_event_log_path = os.environ.get("LOOPBRIDGE_CUDA_EVENT_LOG", "").strip()
    if cuda_event_log_path:
        _orig_fold = lb_mod._fold_request_kv_maps

        def _timed_fold(*args, **kwargs):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            try:
                return _orig_fold(*args, **kwargs)
            finally:
                e_ev.record()
                e_ev.synchronize()
                _ADAPTIVE_STATE["last_step_fold_ms"] = float(
                    _ADAPTIVE_STATE.get("last_step_fold_ms", 0.0)
                ) + float(s_ev.elapsed_time(e_ev))

        lb_mod._fold_request_kv_maps = _timed_fold

    lb_loop_forward = ink_loop_mod.Inkling2LoopModel.forward
    lb_execute_model = mr_mod.GPUModelRunner.execute_model

    # Extract upstream `_state` dict from `lb_loop_forward` closure so `force_full_decode=True`
    # explicitly pins `_state["decode_mode"] = False` and `_state["step_is_decode"] = False`!
    lb_upstream_state: dict[str, Any] | None = None
    for cell in getattr(lb_loop_forward, "__closure__", None) or ():
        val = cell.cell_contents
        if isinstance(val, dict) and "decode_mode" in val and "step_is_decode" in val:
            lb_upstream_state = val
            break
    if lb_upstream_state is None:
        raise RuntimeError(
            "[LoopBridge-Adaptive] Could not locate upstream `_state` dict in `vllm_loopbridge` closure; "
            "refusing to run without explicit `decode_mode` pin."
        )

    # 1. Forward dispatch: force_full_decode -> pristine m-pass teacher (with upstream decode_mode pinned False)
    def _adaptive_loop_forward(self, positions: torch.Tensor, inputs_embeds: torch.Tensor):
        cap_phase = _ADAPTIVE_STATE["capture_phase"]
        if _ADAPTIVE_STATE["force_full_decode"]:
            if cap_phase == "piecewise":
                _ADAPTIVE_STATE["cap_pw_base_calls"] += 1
            elif cap_phase == "g_full":
                _ADAPTIVE_STATE["cap_full_base_calls"] += 1
            elif cap_phase == "g_fast":
                raise RuntimeError("[LoopBridge-Adaptive] force_full_decode leaked True during G_fast capture!")
            prev_dm = lb_upstream_state["decode_mode"]
            lb_upstream_state["decode_mode"] = False
            try:
                return base_orig_loop_forward(self, positions, inputs_embeds)
            finally:
                lb_upstream_state["decode_mode"] = prev_dm
        if cap_phase == "piecewise":
            raise RuntimeError("[LoopBridge-Adaptive] PIECEWISE prefill graph attempted n-pass LoopBridge path!")
        if cap_phase == "g_full":
            raise RuntimeError("[LoopBridge-Adaptive] G_full graph attempted n-pass LoopBridge path!")
        if cap_phase == "g_fast":
            _ADAPTIVE_STATE["cap_fast_lb_calls"] += 1
        return lb_loop_forward(self, positions, inputs_embeds)

    ink_loop_mod.Inkling2LoopModel.forward = _adaptive_loop_forward

    # 2. Dual FULL CUDA Graph + Fixed m-pass PIECEWISE Prefill Capture & Replay
    # Critical upstream fix: vLLM builds PIECEWISE dummy batches with `num_reqs = num_tokens` (1 tok/req),
    # which tricks upstream `vllm_loopbridge._is_pure_decode_batch` into capturing all PIECEWISE prefill
    # graphs (<=512 uncached tokens) as n-pass LoopBridge instead of m-pass base prefill (corrupting
    # skipped-pass raw KV + APC on ~40% of multi-turn turns!). Pinning PIECEWISE capture to `force_full_decode=True`
    # fixes every PIECEWISE prefill graph to 100% exact m-pass frozen base weights & raw KV.
    # Use pristine upstream CudaGraphManager hooks (saved before install_vllm_patch) so twin G_full
    # graphs are captured strictly once rather than duplicating install_vllm_patch's internal capture.
    orig_cg_capture = base_orig_cg_capture
    orig_cg_run_full = base_orig_cg_run_full
    orig_cg_run_pw = base_orig_cg_run_pw
    orig_cg_release = base_orig_cg_release

    def _adaptive_cg_capture(self, create_forward_fn, progress_bar_desc: str = "Capturing CUDA graphs", stream=None):
        _ADAPTIVE_STATE["cap_pw_base_calls"] = 0
        _ADAPTIVE_STATE["cap_fast_lb_calls"] = 0
        _ADAPTIVE_STATE["cap_full_base_calls"] = 0

        def _wrapped_create_forward_fn(desc, warmup: bool):
            inner_fn = create_forward_fn(desc, warmup=warmup)
            if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                def _pw_prefill_fn(cg_mode):
                    prev_f = _ADAPTIVE_STATE["force_full_decode"]
                    prev_cp = _ADAPTIVE_STATE["capture_phase"]
                    prev_dm = lb_upstream_state["decode_mode"]
                    prev_sid = lb_upstream_state["step_is_decode"]
                    _ADAPTIVE_STATE["force_full_decode"] = True
                    _ADAPTIVE_STATE["capture_phase"] = "piecewise"
                    lb_upstream_state["decode_mode"] = False
                    lb_upstream_state["step_is_decode"] = False
                    try:
                        return inner_fn(cg_mode)
                    finally:
                        _ADAPTIVE_STATE["force_full_decode"] = prev_f
                        _ADAPTIVE_STATE["capture_phase"] = prev_cp
                        lb_upstream_state["decode_mode"] = prev_dm
                        lb_upstream_state["step_is_decode"] = prev_sid

                return _pw_prefill_fn
            if desc.cg_mode == CUDAGraphMode.FULL:
                def _fast_decode_fn(cg_mode):
                    prev_f = _ADAPTIVE_STATE["force_full_decode"]
                    prev_cp = _ADAPTIVE_STATE["capture_phase"]
                    prev_sid = lb_upstream_state["step_is_decode"]
                    _ADAPTIVE_STATE["force_full_decode"] = False
                    _ADAPTIVE_STATE["capture_phase"] = "g_fast"
                    lb_upstream_state["step_is_decode"] = True
                    try:
                        return inner_fn(cg_mode)
                    finally:
                        _ADAPTIVE_STATE["force_full_decode"] = prev_f
                        _ADAPTIVE_STATE["capture_phase"] = prev_cp
                        lb_upstream_state["step_is_decode"] = prev_sid

                return _fast_decode_fn
            return inner_fn

        orig_cg_capture(self, _wrapped_create_forward_fn, progress_bar_desc=progress_bar_desc, stream=stream)
        self._lb_full_m_graphs = {}
        if CUDAGraphMode.FULL not in self._capture_descs or self._max_full_descs_to_capture is not None:
            return
        descs = self._capture_descs[CUDAGraphMode.FULL]
        if not descs:
            return
        print(
            f"[LoopBridge-Adaptive] Capturing {len(descs)} twin FULL m-pass CUDA graph(s) "
            f"(threshold={threshold} tok, shared pool)...",
            flush=True,
        )
        prev_force = _ADAPTIVE_STATE["force_full_decode"]
        prev_cp = _ADAPTIVE_STATE["capture_phase"]
        prev_dm = lb_upstream_state["decode_mode"]
        prev_sid = lb_upstream_state["step_is_decode"]
        _ADAPTIVE_STATE["force_full_decode"] = True
        _ADAPTIVE_STATE["capture_phase"] = "g_full"
        lb_upstream_state["decode_mode"] = False
        lb_upstream_state["step_is_decode"] = False
        try:
            with graph_capture(self.device, stream) as context, ExitStack() as stack:
                self.capture_stream = context.stream
                if self.ubatch_runner is not None:
                    stack.callback(self.ubatch_runner.abort_pending_run)
                for desc in descs:
                    forward_fn = create_forward_fn(desc, warmup=True)
                    forward_fn(CUDAGraphMode.NONE)
                    forward_fn = create_forward_fn(desc, warmup=False)
                    full_graph = torch.cuda.CUDAGraph()
                    get_offloader().sync_prev_onload()
                    with (
                        capture_pool(self.pool, self.vllm_config) as pool,
                        torch.cuda.graph(full_graph, pool, stream=self._capture_stream(desc)),
                    ):
                        assert lb_upstream_state["decode_mode"] is False, (
                            "[LoopBridge-Adaptive] Upstream decode_mode leaked True during G_full capture!"
                        )
                        forward_fn(CUDAGraphMode.FULL)
                        get_offloader().join_after_forward()
                    self._lb_full_m_graphs[desc] = full_graph
                    compilation_counter.num_cudagraph_captured += 1
        finally:
            _ADAPTIVE_STATE["force_full_decode"] = prev_force
            _ADAPTIVE_STATE["capture_phase"] = prev_cp
            lb_upstream_state["decode_mode"] = prev_dm
            lb_upstream_state["step_is_decode"] = prev_sid
        expected_pw = len(self._capture_descs.get(CUDAGraphMode.PIECEWISE, []))
        if expected_pw > 0 and _ADAPTIVE_STATE["cap_pw_base_calls"] < expected_pw:
            raise RuntimeError(
                f"[LoopBridge-Adaptive] PIECEWISE m-pass capture mismatch: "
                f"calls={_ADAPTIVE_STATE['cap_pw_base_calls']}, expected>={expected_pw}"
            )
        if _ADAPTIVE_STATE["cap_fast_lb_calls"] < len(descs) or _ADAPTIVE_STATE["cap_full_base_calls"] < len(descs):
            raise RuntimeError(
                f"[LoopBridge-Adaptive] FULL dual-graph capture mismatch: "
                f"fast_calls={_ADAPTIVE_STATE['cap_fast_lb_calls']}, "
                f"full_calls={_ADAPTIVE_STATE['cap_full_base_calls']}, expected>={len(descs)}"
            )
        print(
            f"[LoopBridge-Adaptive] Dual FULL + m-pass PIECEWISE CUDA graphs ready: "
            f"PW_m_pass={expected_pw} (calls={_ADAPTIVE_STATE['cap_pw_base_calls']}), "
            f"G_fast={len(self.graphs)} (calls={_ADAPTIVE_STATE['cap_fast_lb_calls']}), "
            f"G_full={len(self._lb_full_m_graphs)} (calls={_ADAPTIVE_STATE['cap_full_base_calls']})",
            flush=True,
        )

    def _adaptive_cg_run_full(self, desc):
        if _ADAPTIVE_STATE["force_full_decode"]:
            assert lb_upstream_state["decode_mode"] is False, (
                "[LoopBridge-Adaptive] Upstream decode_mode must be False before G_full replay!"
            )
            full_map = getattr(self, "_lb_full_m_graphs", None)
            if not full_map or desc not in full_map:
                raise RuntimeError(f"[LoopBridge-Adaptive] Missing twin FULL m-pass cudagraph for {desc}")
            assert desc.cg_mode == CUDAGraphMode.FULL, f"Expected FULL mode, got {desc.cg_mode}"
            get_offloader().sync_prev_onload()
            full_map[desc].replay()
            return
        return orig_cg_run_full(self, desc)

    def _adaptive_cg_run_pw(self, model, model_inputs):
        if lb_upstream_state["scheduler_active"] and (
            not _ADAPTIVE_STATE["force_full_decode"] or lb_upstream_state["decode_mode"]
        ):
            raise RuntimeError(
                "[LoopBridge-Adaptive] PIECEWISE prefill graph invoked outside clean m-pass prefill state! "
                f"(force_full={_ADAPTIVE_STATE['force_full_decode']}, decode_mode={lb_upstream_state['decode_mode']})"
            )
        prev_dm = lb_upstream_state["decode_mode"]
        lb_upstream_state["decode_mode"] = False
        try:
            return orig_cg_run_pw(self, model, model_inputs)
        finally:
            lb_upstream_state["decode_mode"] = prev_dm

    def _adaptive_cg_release(self):
        if hasattr(self, "_lb_full_m_graphs"):
            self._lb_full_m_graphs.clear()
        return orig_cg_release(self)

    cg_mod.CudaGraphManager.capture = _adaptive_cg_capture
    cg_mod.CudaGraphManager.run_fullgraph = _adaptive_cg_run_full
    cg_mod.CudaGraphManager.run_pw_graph = _adaptive_cg_run_pw
    cg_mod.CudaGraphManager.release_graphs = _adaptive_cg_release

    # 3. 3-Phase Pure Scheduler Separation: prefill vs dec_fast (< T) vs dec_full (>= T)
    def _adaptive_schedule(self, throttle_prefills: bool = False):
        lb_upstream_state["scheduler_active"] = True
        dec_reqs = [r for r in self.running if not r.is_prefill_chunk]
        pre_reqs = [r for r in self.running if r.is_prefill_chunk]
        has_waiting = bool(self.waiting)
        free_slots = self.max_num_running_reqs - len(dec_reqs)

        newly_started = pre_reqs
        if pre_reqs or (has_waiting and free_slots > 0 and not throttle_prefills):
            saved_max = self.max_num_running_reqs
            self.running = pre_reqs
            self.max_num_running_reqs = max(len(pre_reqs), free_slots)
            try:
                out = base_orig_schedule(self, throttle_prefills=False)
                newly_started = self.running
            finally:
                self.running = dec_reqs + newly_started
                self.max_num_running_reqs = saved_max
            if out.total_num_scheduled_tokens > 0 or not dec_reqs:
                return out

        if not dec_reqs:
            return base_orig_schedule(self, throttle_prefills=throttle_prefills)

        rr_flag = bool(getattr(self, "_lb_adapt_rr_full", False))
        chosen_dec, deferred_dec, next_rr = partition_decode_requests(dec_reqs, threshold, rr_flag)
        self._lb_adapt_rr_full = next_rr

        saved_waiting = self.waiting
        saved_kv_hold = self.kv_holding_waiting
        saved_async_kv = self.async_kv_waiting
        self.waiting = sched_mod.create_request_queue(self.policy)
        self.kv_holding_waiting = sched_mod.create_request_queue(self.policy)
        self.async_kv_waiting = sched_mod.create_request_queue(self.policy)
        self.running = chosen_dec
        remaining_chosen = chosen_dec
        try:
            out = base_orig_schedule(self, throttle_prefills=True)
            remaining_chosen = self.running
            return out
        finally:
            if self.waiting:
                saved_waiting.prepend_requests(self.waiting)
            self.waiting = saved_waiting
            self.kv_holding_waiting = saved_kv_hold
            self.async_kv_waiting = saved_async_kv
            self.running = remaining_chosen + deferred_dec + newly_started

    sched_mod.Scheduler.schedule = _adaptive_schedule

    # 4. GPUModelRunner.execute_model: set force_full_decode for pure dec_full steps
    def _adaptive_execute_model(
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
        if not hasattr(self, "_lb_adapt_prompt_len"):
            self._lb_adapt_prompt_len = {}
            self._lb_adapt_computed = {}

        # Preserve caller's `force_full_decode` on dummy_run (critical so G_full capture is NEVER clobbered!)
        if dummy_run:
            return lb_execute_model(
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

        step_is_full_decode = False
        for rid in scheduler_output.finished_req_ids:
            self._lb_adapt_prompt_len.pop(rid, None)
            self._lb_adapt_computed.pop(rid, None)
        for new_req in scheduler_output.scheduled_new_reqs:
            rid = new_req.req_id
            self._lb_adapt_prompt_len[rid] = len(new_req.prompt_token_ids)
            self._lb_adapt_computed[rid] = int(new_req.num_computed_tokens)

        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            resumed = getattr(cached, "resumed_from_preemption", None)
            req_ids = getattr(cached, "req_ids", None)
            cached_n_comp = getattr(cached, "num_computed_tokens", None)
            if resumed and req_ids:
                for idx_r, (rid, is_res) in enumerate(zip(req_ids, resumed)):
                    if is_res and rid in self._lb_adapt_computed:
                        if cached_n_comp is None or idx_r >= len(cached_n_comp):
                            raise RuntimeError(
                                f"[LoopBridge-Adaptive] Resumed request {rid} missing cached.num_computed_tokens"
                            )
                        self._lb_adapt_computed[rid] = int(cached_n_comp[idx_r])

        any_prefill = False
        any_decode = False
        dec_plens: list[int] = []
        dec_toks = 0
        for rid, n_sched in scheduler_output.num_scheduled_tokens.items():
            if rid not in self._lb_adapt_prompt_len:
                raise RuntimeError(
                    f"[LoopBridge-Adaptive] Untracked request id {rid!r} in execute_model; refusing silent fallback."
                )
            plen = self._lb_adapt_prompt_len[rid]
            prev_c = self._lb_adapt_computed.get(rid, 0)
            n_s = int(n_sched)
            if prev_c < plen or n_s > 1:
                any_prefill = True
                self._lb_adapt_computed[rid] = prev_c + n_s
            else:
                any_decode = True
                dec_toks += n_s
                dec_plens.append(int(plen))
                self._lb_adapt_computed[rid] = prev_c + n_s

        if any_decode and not any_prefill:
            step_is_full_decode = classify_decode_batch(dec_plens, threshold)
            step_use_full = step_is_full_decode
            if step_is_full_decode:
                _ADAPTIVE_STATE["full_steps"] += 1
                _ADAPTIVE_STATE["full_toks"] += dec_toks
            else:
                _ADAPTIVE_STATE["fast_steps"] += 1
                _ADAPTIVE_STATE["fast_toks"] += dec_toks
            tot_d = _ADAPTIVE_STATE["fast_toks"] + _ADAPTIVE_STATE["full_toks"]
            if tot_d >= _ADAPTIVE_STATE["next_log_toks"]:
                _ADAPTIVE_STATE["next_log_toks"] = tot_d + 2000
                fast_pct = 100.0 * _ADAPTIVE_STATE["fast_toks"] / max(1, tot_d)
                print(
                    f"[LoopBridge-Adaptive] decode_toks={tot_d} "
                    f"fast_4x1={_ADAPTIVE_STATE['fast_toks']} ({fast_pct:.1f}%) "
                    f"full_4x4={_ADAPTIVE_STATE['full_toks']} ({100.0 - fast_pct:.1f}%) "
                    f"threshold={threshold}",
                    flush=True,
                )
        else:
            # Every prefill step — eager (>512), PIECEWISE (2..512), AND 1-token APC-hit suffix (FULL) —
            # MUST run pristine m-pass frozen base weights & raw KV (`force_full_decode=True`, `decode_mode=False`).
            step_use_full = True

        prev_force = _ADAPTIVE_STATE["force_full_decode"]
        prev_dm = lb_upstream_state["decode_mode"]
        _ADAPTIVE_STATE["force_full_decode"] = step_use_full
        if step_use_full:
            lb_upstream_state["decode_mode"] = False
        try:
            if cuda_event_log_path and scheduler_output.num_scheduled_tokens:
                _ADAPTIVE_STATE["last_step_fold_ms"] = 0.0
                n_sched_tot = sum(int(v) for v in scheduler_output.num_scheduled_tokens.values())
                n_reqs_tot = len(scheduler_output.num_scheduled_tokens)
                n_comp_min = min(
                    self._lb_adapt_computed.get(rid, 0) - int(n_s)
                    for rid, n_s in scheduler_output.num_scheduled_tokens.items()
                )
                step_kind = (
                    "dec_full"
                    if (any_decode and not any_prefill and step_use_full)
                    else ("dec_fast" if (any_decode and not any_prefill) else "prefill_or_verify")
                )
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                ev_s.record()
                res = lb_execute_model(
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
                ev_e.record()
                ev_e.synchronize()
                rec = {
                    "kind": step_kind,
                    "n_sched": n_sched_tot,
                    "n_comp_min": int(n_comp_min),
                    "n_reqs": n_reqs_tot,
                    "force_full": bool(step_use_full),
                    "gpu_ms": round(float(ev_s.elapsed_time(ev_e)), 4),
                    "fold_ms": round(float(_ADAPTIVE_STATE.get("last_step_fold_ms", 0.0)), 4),
                }
                with open(cuda_event_log_path, "a", encoding="utf-8") as _efh:
                    _efh.write(json.dumps(rec) + "\n")
                return res
            return lb_execute_model(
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
            _ADAPTIVE_STATE["force_full_decode"] = prev_force
            lb_upstream_state["decode_mode"] = prev_dm

    mr_mod.GPUModelRunner.execute_model = _adaptive_execute_model
    _ADAPTIVE_INSTALLED = True
    print(
        f"[LoopBridge-Adaptive] Installed Dual-Graph Turn-Adaptive patch (adaptive_ctx_threshold={threshold})",
        flush=True,
    )


def ensure_adaptive_sitecustomize_bootstrap(harness_root: Path, loopbridge_repo: Path) -> Path:
    """Create a portable sitecustomize.py bootstrap dir that chains adaptive + upstream LoopBridge hooks."""
    h_str = str(harness_root.resolve())
    lb_str = str(loopbridge_repo.resolve())
    tag = hashlib.sha256(f"{h_str}:{lb_str}".encode("utf-8")).hexdigest()[:8]
    hook_dir = Path(tempfile.gettempdir()) / f"lb_adapt_vllm_sitehook_{os.getuid()}_{tag}"
    hook_dir.mkdir(parents=True, exist_ok=True)
    sc_path = hook_dir / "sitecustomize.py"
    code = (
        "import importlib.util, os, sys, traceback\n"
        f"_HARNESS_ROOT = {h_str!r}\n"
        f"_LB_REPO = {lb_str!r}\n"
        "for _p in (_HARNESS_ROOT, _LB_REPO):\n"
        "    if _p not in sys.path:\n"
        "        sys.path.insert(0, _p)\n"
        "try:\n"
        "    if os.environ.get('LOOPBRIDGE_ADAPTIVE_CFG'):\n"
        "        try:\n"
        "            from inkling.swebench.vllm_loopbridge_dualgraph import install_adaptive_vllm_patch\n"
        "        except ImportError:\n"
        "            from vllm_loopbridge_dualgraph import install_adaptive_vllm_patch\n"
        "        install_adaptive_vllm_patch()\n"
        "    elif os.environ.get('LOOPBRIDGE_VLLM_CFG'):\n"
        "        from inkling.vllm_loopbridge import install_vllm_patch\n"
        "        install_vllm_patch()\n"
        "except Exception:\n"
        "    traceback.print_exc()\n"
        "    sys.stderr.flush()\n"
        "    os._exit(2)\n"
        "_this = os.path.abspath(__file__)\n"
        "for _p in list(sys.path):\n"
        "    _cand = os.path.join(_p, 'sitecustomize.py')\n"
        "    if os.path.isfile(_cand) and os.path.abspath(_cand) != _this:\n"
        "        _spec = importlib.util.spec_from_file_location('_lb_adapt_chained_sitecustomize', _cand)\n"
        "        if _spec and _spec.loader:\n"
        "            _mod = importlib.util.module_from_spec(_spec)\n"
        "            _spec.loader.exec_module(_mod)\n"
        "        break\n"
    )
    if not sc_path.exists() or sc_path.read_text(encoding="utf-8") != code:
        sc_path.write_text(code, encoding="utf-8")
    return hook_dir


def main() -> None:
    harness_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Launch Dual-Graph Turn-Adaptive LoopBridge vLLM server.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_srv = sub.add_parser("serve")
    p_srv.add_argument("--model", required=True)
    p_srv.add_argument(
        "--loopbridge-repo",
        default=str(Path(__file__).resolve().parents[2]),
        help="Path to LoopBridge repository root (defaults to parent repo containing inkling/).",
    )
    p_srv.add_argument("--mode", choices=("loopbridge", "training_free"), default="loopbridge")
    p_srv.add_argument("--m", type=int, default=4)
    p_srv.add_argument("--n", type=int, default=1)
    p_srv.add_argument("--checkpoint", default=None)
    p_srv.add_argument("--pass-pairing", choices=("tail", "anchored"), default="tail")
    p_srv.add_argument("--adaptive-ctx-threshold", type=int, required=True)
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--max-model-len", type=int, default=262144)
    p_srv.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p_srv.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])

    args = parser.parse_args()
    assert args.m > args.n >= 1, f"Adaptive LoopBridge requires m > n >= 1 (got m={args.m}, n={args.n})"
    if args.mode == "loopbridge" and not args.checkpoint:
        raise ValueError("--checkpoint is required when --mode loopbridge")

    # Policy I-exact safe GPU util (leaving headroom for Global-3 shadow buffers + dual graph pool)
    safe_util = round(0.08 + 0.74 / (1.0 + (2 * args.n + 1) / (2 * args.m + 2)), 2)
    gpu_util = min(args.gpu_memory_utilization, safe_util)

    lb_cfg = {
        "mode": args.mode,
        "m": args.m,
        "n": args.n,
        "checkpoint": args.checkpoint or None,
        "pass_pairing": args.pass_pairing,
        "multi_turn_policy": "inc_exact",
    }
    adapt_cfg = {
        "adaptive_ctx_threshold": int(args.adaptive_ctx_threshold),
    }
    uid = os.getuid()
    pid = os.getpid()
    lb_cfg_file = Path(tempfile.gettempdir()) / f"lb_vllm_{uid}_{pid}_{args.m}_{args.n}_{args.port}.json"
    adapt_cfg_file = Path(tempfile.gettempdir()) / f"lb_adapt_{uid}_{pid}_{args.m}_{args.n}_{args.port}.json"
    lb_cfg_file.write_text(json.dumps(lb_cfg, indent=2) + "\n", encoding="utf-8")
    adapt_cfg_file.write_text(json.dumps(adapt_cfg, indent=2) + "\n", encoding="utf-8")

    lb_repo = Path(args.loopbridge_repo)
    hook_dir = ensure_adaptive_sitecustomize_bootstrap(harness_root, lb_repo)
    env = os.environ.copy()
    env["LOOPBRIDGE_VLLM_CFG"] = str(lb_cfg_file)
    env["LOOPBRIDGE_ADAPTIVE_CFG"] = str(adapt_cfg_file)
    prev_pypath = env.get("PYTHONPATH", "")
    py_parts = [str(hook_dir), str(harness_root), str(lb_repo)] + ([prev_pypath] if prev_pypath else [])
    env["PYTHONPATH"] = os.pathsep.join(py_parts)

    base_loop_cfg = {
        "num_passes": 3,
        "core_start": 6,
        "core_end": 18,
        "gate_rank": 64,
        "is_varloop": True,
    }
    cfg_json_p = Path(args.model) / "config.json"
    if cfg_json_p.exists():
        try:
            raw_cfg = json.loads(cfg_json_p.read_text(encoding="utf-8"))
            tc = raw_cfg.get("text_config", raw_cfg)
            if isinstance(tc.get("loop_config"), dict):
                base_loop_cfg = dict(tc["loop_config"])
        except Exception:
            pass
    overrides = json.dumps({"text_config": {"loop_config": base_loop_cfg, "loop_num_passes": args.m}})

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
        "--hf-overrides",
        overrides,
        "--enable-prefix-caching",
        "--no-enable-extensible-kv-cache",
    ]
    extra = list(args.extra_args or [])
    if "--max-num-batched-tokens" not in extra:
        cmd += ["--max-num-batched-tokens", "16384"]
    if extra:
        cmd += extra

    print(
        f"[LoopBridge-Adaptive] Exec (T={args.adaptive_ctx_threshold}, gpu_util={gpu_util}): {' '.join(cmd)}",
        flush=True,
    )
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
