"""Memory-efficient LoopBridge distillation launcher with bit-exact chunked LM-head + JSD loss.

Why this wrapper exists
-----------------------
Upstream `inkling.model.InklingLoopBridgeSystem.forward_kl` materializes full `[B, S, V]`
fp32 logits/log-probs (`V = 200,000`) and up to ~10 simultaneous copies inside Generalized JSD
(`teacher_logp`, `student_logp`, `t_lp`, `s_lp`, `log_m`, `F.kl_div` saved tensors).
For multi-turn agentic coding rows with both long prefix (`P = 28K–46K`) and long suffix
(`S = 3.5K–4.1K`, each `[S, V]` fp32 tensor = `3.05 GiB`), that adds `~34–38 GiB` of peak
VRAM on top of the 26.4B BF16 backbone + decode activations and causes CUDA OOM on a single high-memory GPU.

This launcher monkey-patches `InklingLoopBridgeSystem.forward_kl` to keep only the compact
hidden states (`[N_keep, H]`, `~16 MiB` for `S = 4096`) across `self.base.model(...)`, then
computes `lm_head` + `logit_softcap` + `log_softmax` + JSD/KL + metrics in checkpointed
token chunks (`chunk_size = 256`, `~1.6 GiB` peak). The loss, metrics, and gradients are
mathematically identical to the unchunked implementation while saving `~34 GiB` peak VRAM
and preserving 100% dataset/checkpoint compatibility with `inkling.train_inkling`.
"""

from __future__ import annotations

import math
import os
from typing import Callable

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_mod


DEFAULT_LOSS_CHUNK_SIZE = 256
DEFAULT_MLP_CHUNK_SIZE = 2048
LAZY_MASK_SEQ_THRESHOLD = 4096


class _LazyRelativeDistance:
    """Zero-VRAM bit-exact slicer replacing `[L, L]` int64 `get_relative_distance` (43.8 GiB at 54K!)."""

    def __init__(self, q_length: int, kv_length: int, q_offset: int, kv_offset: int, device: torch.device) -> None:
        self.q_length = int(q_length)
        self.kv_length = int(kv_length)
        self.q_offset = int(q_offset)
        self.kv_offset = int(kv_offset)
        self.device = device
        self.shape = (self.q_length, self.kv_length)

    def __getitem__(self, idx) -> torch.Tensor:
        if not isinstance(idx, tuple) or len(idx) != 2:
            raise TypeError(f"_LazyRelativeDistance expects 2D slice, got {idx!r}")
        q_sl, k_sl = idx
        qs, qe, qst = q_sl.indices(self.q_length)
        ks, ke, kst = k_sl.indices(self.kv_length)
        qp = torch.arange(qs, qe, qst, device=self.device, dtype=torch.long) + self.q_offset
        kp = torch.arange(ks, ke, kst, device=self.device, dtype=torch.long) + self.kv_offset
        return qp[:, None] - kp[None, :]


class _LazyCausalMask:
    """Zero-VRAM bit-exact 4D `[B, 1, L, L]` causal/sliding mask slicer (saves ~11 GiB at 54K)."""

    def __init__(
        self,
        mask_2d: torch.Tensor | None,
        seq_len: int,
        sliding_window: int | None,
        *,
        is_bool: bool,
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int = 1,
    ) -> None:
        self.mask_2d = None if mask_2d is None else mask_2d.to(device=device, dtype=torch.bool)
        self.seq_len = int(seq_len)
        self.sliding_window = None if sliding_window is None else int(sliding_window)
        self.is_bool = bool(is_bool)
        self.dtype = dtype
        self.device = device
        self.batch_size = int(mask_2d.shape[0]) if mask_2d is not None else int(batch_size)
        self.shape = (self.batch_size, 1, self.seq_len, self.seq_len)

    def __getitem__(self, idx) -> torch.Tensor:
        if not isinstance(idx, tuple) or len(idx) != 4:
            raise TypeError(f"_LazyCausalMask expects 4D slice, got {idx!r}")
        b_sl, h_sl, q_sl, k_sl = idx
        qs, qe, qst = q_sl.indices(self.seq_len)
        ks, ke, kst = k_sl.indices(self.seq_len)
        qp = torch.arange(qs, qe, qst, device=self.device, dtype=torch.long)[:, None]
        kp = torch.arange(ks, ke, kst, device=self.device, dtype=torch.long)[None, :]
        allowed = kp <= qp
        if self.sliding_window is not None:
            allowed = allowed & ((qp - kp) < self.sliding_window)
        if self.mask_2d is not None:
            m_k = self.mask_2d[b_sl, ks:ke:kst]
            if m_k.ndim == 1:
                m_k = m_k.unsqueeze(0)
            allowed = allowed[None, None, :, :] & m_k[:, None, None, :]
        else:
            b_idx = range(*b_sl.indices(self.batch_size)) if isinstance(b_sl, slice) else [b_sl]
            allowed = allowed[None, None, :, :].expand(len(b_idx), 1, -1, -1)
        if self.is_bool:
            return allowed
        zero = torch.zeros((), device=self.device, dtype=self.dtype)
        neg_inf = torch.tensor(torch.finfo(self.dtype).min, device=self.device, dtype=self.dtype)
        return torch.where(allowed, zero, neg_inf)


def install_lazy_relative_distance(threshold: int = LAZY_MASK_SEQ_THRESHOLD) -> bool:
    """Replace `[L, L]` int64 `get_relative_distance` with zero-VRAM `_LazyRelativeDistance` for long `cache is None`."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink

    if getattr(m_ink, "_lb_lazy_rel_installed", False):
        return False
    orig_fn = m_ink.get_relative_distance

    def _lazy_get_relative_distance(inputs_embeds: torch.Tensor, cache, is_sliding: bool):
        if cache is None and inputs_embeds.shape[1] > threshold:
            q_len = int(inputs_embeds.shape[1])
            return _LazyRelativeDistance(q_len, q_len, 0, 0, inputs_embeds.device)
        return orig_fn(inputs_embeds, cache, is_sliding)

    m_ink.get_relative_distance = _lazy_get_relative_distance
    m_ink._lb_lazy_rel_installed = True
    m_ink._lb_orig_get_relative_distance = orig_fn
    return True


def build_lazy_causal_mask_mapping(
    base,
    full_mask: torch.Tensor,
    full_pos: torch.Tensor,
    *,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict:
    """Build exact lazy causal/sliding mask dict matching `Inkling2LoopTextModel.forward` at 0 VRAM."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink

    cfg = base.config
    if hasattr(cfg, "text_config"):
        cfg = cfg.text_config
    # Probe tiny 4-token reference mask ONCE to match exact bool vs additive float convention of current attn impl
    probe_len = 8
    probe_emb = torch.zeros((1, probe_len, cfg.hidden_size), device=device, dtype=dtype)
    probe_pos = torch.arange(probe_len, device=device, dtype=torch.long).unsqueeze(0)
    probe_mask = torch.ones((1, probe_len), device=device, dtype=full_mask.dtype)
    probe_kwargs = {
        "config": cfg,
        "inputs_embeds": probe_emb,
        "attention_mask": probe_mask,
        "cache": None,
        "position_ids": probe_pos,
    }
    ref_full = m_ink.create_causal_mask(**probe_kwargs)
    ref_sw = m_ink.create_sliding_window_causal_mask(**probe_kwargs)

    # Note: for `attention_mask=all-1s`, `create_causal_mask` may return None on sdpa/fa2;
    # however `_enable_chunked_rel_attention` slices non-square `[512, ke]` chunks which ALWAYS need an explicit causal mask!
    if ref_full is None:
        is_bool_full = True
        dt_full = torch.bool
    else:
        is_bool_full = ref_full.dtype == torch.bool
        dt_full = ref_full.dtype
    if ref_sw is None:
        is_bool_sw = is_bool_full
        dt_sw = dt_full
    else:
        is_bool_sw = ref_sw.dtype == torch.bool
        dt_sw = ref_sw.dtype

    sw = getattr(cfg, "sliding_window", None)
    # Linear attention conv mask is tiny [B, L] (~54 KB) — call exact upstream helper directly
    dummy_emb = torch.empty((full_mask.shape[0], seq_len, 1), device=device, dtype=dtype)
    lin_mask = m_ink.create_recurrent_attention_mask(
        config=cfg,
        inputs_embeds=dummy_emb,
        attention_mask=full_mask,
        cache=None,
        position_ids=full_pos,
    )
    return {
        "full_attention": _LazyCausalMask(
            full_mask, seq_len, None, is_bool=is_bool_full, dtype=dt_full, device=device
        ),
        "sliding_attention": _LazyCausalMask(
            full_mask, seq_len, sw, is_bool=is_bool_sw, dtype=dt_sw, device=device
        ),
        "linear_attention": lin_mask,
    }


def install_chunked_moe_mlp(base, chunk_size: int | None = None) -> int:
    """Chunk + checkpoint token-wise MoE MLP along sequence dim during grad-enabled forward.

    Why: For `mode='distilled'` (`use_cache=False`) on 50K–55K multi-turn coding rows, routing all
    `54K * top_k(8) = 434K` expert-token rows at once inside `_grouped_mm` spikes ~25–30 GiB and
    triggers CUDA OOM on a single high-memory GPU during layer recomputation. Because each MoE MLP is strictly
    token-wise independent (`[B, L, H] -> [B, L, H]`), sequence chunking + non-reentrant checkpointing
    is mathematically bit-equivalent for both forward outputs and gradients while capping MLP activation
    VRAM to ~1 GiB.
    """
    import types

    eff_chunk = (
        int(chunk_size)
        if chunk_size is not None
        else int(os.environ.get("LB_MLP_CHUNK_SIZE", str(DEFAULT_MLP_CHUNK_SIZE)))
    )
    if eff_chunk <= 0:
        return 0

    layers = getattr(getattr(base, "model", base), "layers", None)
    if layers is None:
        return 0

    n_patched = 0
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or getattr(mlp, "_lb_chunked_mlp", False):
            continue
        orig_fwd = mlp.forward

        def _make_fwd(fn, csz: int):
            def _chunked_mlp(self, hidden_states: torch.Tensor, *args, **kwargs):
                if (
                    not torch.is_grad_enabled()
                    or args
                    or kwargs
                    or not isinstance(hidden_states, torch.Tensor)
                    or hidden_states.ndim != 3
                    or hidden_states.shape[1] <= csz
                ):
                    return fn(hidden_states, *args, **kwargs)
                seq_len = hidden_states.shape[1]
                out_chunks = []
                for start in range(0, seq_len, csz):
                    end = min(start + csz, seq_len)
                    hs_c = hidden_states[:, start:end]
                    out_c = ckpt_mod.checkpoint(fn, hs_c, use_reentrant=False)
                    out_chunks.append(out_c)
                return torch.cat(out_chunks, dim=1)

            return _chunked_mlp

        mlp.forward = types.MethodType(_make_fwd(orig_fwd, eff_chunk), mlp)
        mlp._lb_chunked_mlp = True
        n_patched += 1
    return n_patched


def compute_chunked_jsd_kl(
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    s_hidden_keep: torch.Tensor,
    t_hidden_keep: torch.Tensor,
    target_keep: torch.Tensor,
    *,
    jsd_beta: float,
    chunk_size: int = DEFAULT_LOSS_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact Forward-KL / Generalized-JSD loss & metrics over compacted hidden states.

    Args:
        lm_head_fn: Maps `[C, H]` hidden states -> `[C, V]` fp32 softcapped logits.
        s_hidden_keep: `[N, H]` student hidden states at supervised (`smask == 1`) positions.
        t_hidden_keep: `[N, H]` detached frozen teacher hidden states at identical positions.
        target_keep: `[N]` int64 target token IDs at identical positions.
        jsd_beta: `0.0` for pure Forward KL; `(0, 1)` for curvature-matched Generalized JSD.
        chunk_size: Number of suffix tokens per checkpointed vocab chunk.

    Returns:
        `(loss_sum, metrics)` where `metrics = stack(kl_metric_sum, ce_sum, tce_sum, n_tok)`.
    """
    n_keep = int(target_keep.shape[0])
    device = s_hidden_keep.device
    if n_keep == 0:
        zero = s_hidden_keep.sum().float() * 0.0
        z_m = torch.zeros(4, device=device, dtype=torch.float32)
        return zero, z_m

    if jsd_beta > 0.0:
        assert 0.0 < jsd_beta < 1.0, f"jsd_beta must be in (0, 1), got {jsd_beta}"
        log_beta = math.log(jsd_beta)
        log_one_minus_beta = math.log(1.0 - jsd_beta)
        denom = jsd_beta * (1.0 - jsd_beta)
    else:
        log_beta = 0.0
        log_one_minus_beta = 0.0
        denom = 1.0

    def _chunk_fn(
        sh_c: torch.Tensor,
        th_c: torch.Tensor,
        tgt_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            t_lp = lm_head_fn(th_c).log_softmax(dim=-1)
        s_lp = lm_head_fn(sh_c).log_softmax(dim=-1)
        if jsd_beta > 0.0:
            log_m = torch.logaddexp(t_lp + log_beta, s_lp + log_one_minus_beta)
            kl_tm = F.kl_div(log_m, t_lp, reduction="sum", log_target=True)
            kl_sm = F.kl_div(log_m, s_lp, reduction="sum", log_target=True)
            loss_c = (jsd_beta * kl_tm + (1.0 - jsd_beta) * kl_sm) / denom
            with torch.no_grad():
                kl_c = F.kl_div(s_lp.detach(), t_lp, reduction="sum", log_target=True)
        else:
            loss_c = F.kl_div(s_lp, t_lp, reduction="sum", log_target=True)
            kl_c = loss_c.detach()
        with torch.no_grad():
            idx = tgt_c.unsqueeze(-1)
            ce_c = -s_lp.detach().gather(-1, idx).sum()
            tce_c = -t_lp.gather(-1, idx).sum()
        return loss_c, kl_c, ce_c, tce_c

    use_ckpt = torch.is_grad_enabled() and s_hidden_keep.requires_grad
    loss_chunks: list[torch.Tensor] = []
    kl_total = torch.zeros((), device=device, dtype=torch.float32)
    ce_total = torch.zeros((), device=device, dtype=torch.float32)
    tce_total = torch.zeros((), device=device, dtype=torch.float32)

    step = max(1, int(chunk_size))
    for start in range(0, n_keep, step):
        end = min(start + step, n_keep)
        sh_c = s_hidden_keep[start:end]
        th_c = t_hidden_keep[start:end]
        tgt_c = target_keep[start:end]
        if use_ckpt:
            loss_c, kl_c, ce_c, tce_c = ckpt_mod.checkpoint(
                _chunk_fn, sh_c, th_c, tgt_c, use_reentrant=False
            )
        else:
            loss_c, kl_c, ce_c, tce_c = _chunk_fn(sh_c, th_c, tgt_c)
        loss_chunks.append(loss_c)
        kl_total = kl_total + kl_c.detach().float()
        ce_total = ce_total + ce_c.detach().float()
        tce_total = tce_total + tce_c.detach().float()

    loss_sum = torch.stack(loss_chunks).sum()
    n_tok = torch.tensor(float(n_keep), device=device, dtype=ce_total.dtype)
    return loss_sum, torch.stack((kl_total, ce_total, tce_total, n_tok))


def _tiled_eager_attention_impl(
    repeat_kv_fn,
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    q_tile: int = 256,
):
    """Bit-exact query-tiled eager attention (cuts [B,H,Q,K] fp32 softmax from 29.5 GiB -> 3.7 GiB at 128K)."""
    key_states = repeat_kv_fn(key, module.num_key_value_groups)
    value_states = repeat_kv_fn(value, module.num_key_value_groups)
    q_len = int(query.shape[2])
    k_len = int(key_states.shape[2])
    use_ckpt = torch.is_grad_enabled()

    def _tile_fn(q_c, k_s, v_s, pb_c, am_c, sk_c):
        w = torch.matmul(q_c, k_s.transpose(2, 3)) * scaling
        if pb_c is not None:
            w = w + pb_c
        if am_c is not None:
            w = w + am_c
        if sk_c is not None:
            comb = torch.cat([w, sk_c], dim=-1).float()
            w = F.softmax(comb, dim=-1)[..., :-1].to(q_c.dtype)
        else:
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(q_c.dtype)
        w = F.dropout(w, p=dropout, training=module.training)
        return torch.matmul(w, v_s)

    out_chunks = []
    for q0 in range(0, q_len, q_tile):
        q1 = min(q0 + q_tile, q_len)
        q_c = query[:, :, q0:q1, :]
        pb_c = position_bias[:, :, q0:q1, :] if (position_bias is not None and position_bias.shape[-2] == q_len) else position_bias
        am_c = attention_mask[:, :, q0:q1, :] if (attention_mask is not None and attention_mask.shape[-2] == q_len) else attention_mask
        sk_c = sinks[:, :, q0:q1, :] if (sinks is not None and sinks.shape[-2] == q_len) else sinks
        if use_ckpt:
            o_c = ckpt_mod.checkpoint(_tile_fn, q_c, key_states, value_states, pb_c, am_c, sk_c, use_reentrant=False)
        else:
            o_c = _tile_fn(q_c, key_states, value_states, pb_c, am_c, sk_c)
        out_chunks.append(o_c)
    attn_output = torch.cat(out_chunks, dim=2).transpose(1, 2).contiguous()
    return attn_output, None


def install_tiled_eager_attention(q_tile: int = 256, qk_threshold: int = 16_000_000) -> bool:
    """Patch `modeling_inkling2_loop.eager_attention_forward` with exact query tiling for long Q*K."""
    from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink

    if getattr(m_ink, "_lb_tiled_eager_installed", False):
        return False
    orig_fn = m_ink.eager_attention_forward
    repeat_kv_fn = m_ink.repeat_kv

    def _wrapped_eager_attention(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        position_bias: torch.Tensor | None = None,
        sinks: torch.Tensor | None = None,
        **kwargs,
    ):
        q_len = int(query.shape[2])
        k_len = int(key.shape[2])
        if (
            q_len > q_tile
            and q_len * k_len > qk_threshold
            and not kwargs.get("output_attentions", False)
        ):
            return _tiled_eager_attention_impl(
                repeat_kv_fn,
                module,
                query,
                key,
                value,
                attention_mask,
                scaling,
                dropout=dropout,
                position_bias=position_bias,
                sinks=sinks,
                q_tile=q_tile,
            )
        return orig_fn(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
            **kwargs,
        )

    m_ink.eager_attention_forward = _wrapped_eager_attention
    m_ink._lb_tiled_eager_installed = True
    m_ink._lb_orig_eager_attention = orig_fn
    return True


def install_chunked_forward_kl(chunk_size: int | None = None) -> int:
    """Monkey-patch `InklingLoopBridgeSystem.forward_kl` with bit-exact chunked LM-head + JSD (delegating tiled eager attention to `inkling.model`)."""
    from inkling import model as model_mod

    model_mod.install_tiled_eager_attention()
    model_mod.install_lazy_relative_distance()

    eff_chunk = (
        int(chunk_size)
        if chunk_size is not None
        else int(os.environ.get("LB_LOSS_CHUNK_SIZE", str(DEFAULT_LOSS_CHUNK_SIZE)))
    )

    def _chunked_forward_kl(
        self,
        prefix: torch.Tensor,
        pmask: torch.Tensor,
        suffix: torch.Tensor,
        smask: torch.Tensor,
        m: int,
        n: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dec_in = torch.cat([prefix[:, -1:], suffix[:, :-1]], dim=1)
        full_mask = torch.cat([pmask, smask[:, :-1]], dim=1)
        full_pos = model_mod.compute_position_ids(full_mask)
        P = prefix.shape[1]
        dec_pos = full_pos[:, P - 1 :]

        # 1. Frozen Original teacher (adapter strictly OFF) — keep compact hidden states only
        t_passes = int(getattr(self.cfg, "teacher_passes", 3))
        with torch.no_grad():
            _, teacher_pre_cache = self._run_prefill_chunked(
                prefix[:, :-1],
                pmask[:, :-1],
                num_passes=t_passes,
                adapter_on=False,
                chunk_size=2048,
                return_logits=False,
            )
            if self.cfg.mode == "loopbridge" and m == t_passes:
                student_pre_cache = teacher_pre_cache
                t_dec_cache = model_mod.clone_full_cache(teacher_pre_cache, training=False)
            else:
                student_pre_cache = None
                t_dec_cache = teacher_pre_cache

            model_mod.set_loop_passes(self.base, t_passes)
            self.adapter_state["on"] = False
            t_out = self.base.model(
                input_ids=dec_in,
                attention_mask=full_mask,
                position_ids=dec_pos,
                cache=t_dec_cache,
                use_cache=True,
            )
            t_hidden = t_out.last_hidden_state.detach()
            del t_out, t_dec_cache
            if self.cfg.mode != "loopbridge":
                del teacher_pre_cache
                torch.cuda.empty_cache()

        # 2. Student forward — keep compact hidden states only
        if self.cfg.mode == "loopbridge":
            if student_pre_cache is None:
                with torch.no_grad():
                    _, student_pre_cache = self._run_prefill_chunked(
                        prefix[:, :-1],
                        pmask[:, :-1],
                        num_passes=m,
                        adapter_on=False,
                        chunk_size=2048,
                        return_logits=False,
                    )
            s_dec_cache = model_mod.build_aligned_decode_cache(
                student_pre_cache,
                m=m,
                n=n,
                config=self.config,
                kv_maps=self.kv_maps,
                training=True,
                pass_pairing=getattr(self.cfg, "pass_pairing", "tail"),
            )
            del student_pre_cache
            model_mod.set_loop_passes(self.base, n)
            self.adapter_state["on"] = True
            s_out = self.base.model(
                input_ids=dec_in,
                attention_mask=full_mask,
                position_ids=dec_pos,
                cache=s_dec_cache,
                use_cache=True,
            )
            s_hidden = s_out.last_hidden_state
            del s_out, s_dec_cache
        elif self.cfg.mode == "distilled":
            assert m == n, f"Distilled mode requires m == n, got {m}/{n}"
            model_mod.install_chunked_moe_mlp(self.base)
            model_mod.install_lazy_relative_distance()
            model_mod.set_loop_passes(self.base, n)
            self.adapter_state["on"] = True
            full_ids = torch.cat([prefix, suffix[:, :-1]], dim=1)
            seq_len = int(full_ids.shape[1])
            attn_mask_arg: object = full_mask
            if seq_len > LAZY_MASK_SEQ_THRESHOLD:
                attn_mask_arg = model_mod.build_lazy_causal_mask_mapping(
                    self.base,
                    full_mask,
                    full_pos,
                    seq_len=seq_len,
                    dtype=next(self.base.parameters()).dtype,
                    device=full_ids.device,
                )
            s_out = self.base.model(
                input_ids=full_ids,
                attention_mask=attn_mask_arg,
                position_ids=full_pos,
                use_cache=False,
            )
            s_hidden = s_out.last_hidden_state[:, P - 1 :]
            del s_out, attn_mask_arg
        else:
            raise ValueError(f"forward_kl unsupported for mode={self.cfg.mode}")

        # 3. Checkpointed chunked LM-head + JSD/KL loss (mathematically bit-equivalent)
        keep = smask.bool()
        s_h_keep = s_hidden[keep]
        t_h_keep = t_hidden[keep]
        tgt_keep = suffix[keep]
        del s_hidden, t_hidden
        return compute_chunked_jsd_kl(
            self._lm_head_logits,
            s_h_keep,
            t_h_keep,
            tgt_keep,
            jsd_beta=float(getattr(self.cfg, "jsd_beta", 0.0)),
            chunk_size=eff_chunk,
        )

    model_mod.InklingLoopBridgeSystem.forward_kl = _chunked_forward_kl
    model_mod.InklingLoopBridgeSystem._lb_chunked_loss = eff_chunk
    return eff_chunk


def install_warm_start_hook(init_ckpt_path: str) -> None:
    """Load ONLY trainable adapter weights from `init_ckpt_path` (fresh AdamW + fresh cosine LR)."""
    from inkling import model as model_mod

    orig_init = model_mod.InklingLoopBridgeSystem.__init__

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        ckpt = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["trainable_state"] if isinstance(ckpt, dict) and "trainable_state" in ckpt else ckpt
        self.load_trainable_state(state)
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                f"[train_chunked_jsd_oom] Warm-started trainable weights ONLY from {init_ckpt_path} "
                f"(fresh optimizer & LR schedule)",
                flush=True,
            )

    model_mod.InklingLoopBridgeSystem.__init__ = _patched_init


def main() -> None:
    import sys

    # Extract optional `--init-ckpt <path>` before handing remaining args to `inkling.train_inkling`
    init_ckpt: str | None = None
    has_resume = "--resume" in sys.argv
    cleaned_argv: list[str] = []
    i = 0
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--init-ckpt":
            if i + 1 >= len(sys.argv):
                raise ValueError("--init-ckpt requires a checkpoint path")
            init_ckpt = sys.argv[i + 1]
            i += 2
            continue
        if arg.startswith("--init-ckpt="):
            init_ckpt = arg.split("=", 1)[1]
            i += 1
            continue
        cleaned_argv.append(arg)
        i += 1
    sys.argv = cleaned_argv

    eff_chunk = install_chunked_forward_kl()
    if init_ckpt and not has_resume:
        install_warm_start_hook(init_ckpt)
    elif init_ckpt and has_resume and int(os.environ.get("RANK", "0")) == 0:
        print(
            f"[train_chunked_jsd_oom] Ignoring --init-ckpt={init_ckpt} because --resume is active.",
            flush=True,
        )
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            f"[train_chunked_jsd_oom] Installed chunked LM-head + JSD forward_kl (chunk_size={eff_chunk})",
            flush=True,
        )
    from inkling import train_inkling

    train_inkling.main()


if __name__ == "__main__":
    main()
