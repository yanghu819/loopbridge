---
license: mit
library_name: pytorch
pipeline_tag: text-generation
tags:
  - loopbridge
  - ouro
  - inkling
  - looped-language-model
  - recurrent-depth
  - kv-cache
  - vllm
---

# LoopBridge Checkpoints (24 SHA256-Verified Adapters)

Official adapter checkpoints for **[LoopBridge: Deep Prefill, Shallow Decode for Efficient Looped Transformers](https://github.com/yanghu819/loopbridge)**

Every checkpoint below is SHA256-verified in [`SHA256SUMS.txt`](SHA256SUMS.txt) (matched to [`inkling/results/provenance.json`](https://github.com/yanghu819/loopbridge/blob/main/inkling/results/provenance.json) and [`ouro/results/provenance/`](https://github.com/yanghu819/loopbridge/tree/main/ouro/results/provenance)). Two Stage-2 SWE-bench Verified checkpoints (`lb_4_1_agent_v10/checkpoint-11m.pt` [732.8 MB] and `distilled_1_1_35m/stage2/checkpoint-11m.pt`) are pending cluster export approval; all 4,500 per-item SWE-bench Verified evaluation rows across all 9 Full-500 runs are committed in [`inkling/results/swebench/`](https://github.com/yanghu819/loopbridge/tree/main/inkling/results/swebench).

- **GitHub & Paper:** [https://github.com/yanghu819/loopbridge](https://github.com/yanghu819/loopbridge)
- **Training & Eval Data (9 archives):** [Hugging Face (`yanghu819/LoopBridge-Data`)](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) · [ModelScope (`torushy/LoopBridge-Data`)](https://modelscope.cn/datasets/torushy/LoopBridge-Data)
- **ModelScope Mirror:** [https://modelscope.cn/models/torushy/LoopBridge](https://modelscope.cn/models/torushy/LoopBridge)
- **Base Models:** [Ouro-2.6B](https://modelscope.cn/models/bytedance-community/Ouro-2.6B) · [Ouro-2.6B-Thinking](https://modelscope.cn/models/bytedance-community/Ouro-2.6B-Thinking) · [Ouro-1.4B](https://modelscope.cn/models/bytedance-community/Ouro-1.4B) · [Ouro-1.4B-Thinking](https://modelscope.cn/models/bytedance-community/Ouro-1.4B-Thinking) · [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) · [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

## 26.4B Sparse-MoE Looped Transformers (`TML-d24-varloop` & `Inkling-2-Mini`, vLLM)

Evaluated across SWE-bench Verified (`Stage-1` below = `71.6%` Full 500 / `71.56%` Non-Dev-450 [450 issues outside Dev-50, archived as `Blind-450`]; `Stage-2` 3-seed `73.67 ± 0.42%` Full 500 / `73.19 ± 0.46%` Non-Dev-450 in `110.0 s`), uncapped `T=1.0, top_p=1.0, avg@4` single-turn benchmarks (GPQA Diamond, GraphWalks 256K, MRCR 512K), `BrowseComp-Plus` avg@2 (16,600 core eps) + `SymConf@1..4`, external `Qwen3-235B` `tau^2-bench` avg@4 (13,344 eps), and isolated single-GPU live vLLM `Policy I-exact` serving sweeps (training budgets `12M` / `18M` / `24M` / `32M` / `48M` denote supervised target-token budgets; see [`inkling/results/provenance.json`](https://github.com/yanghu819/loopbridge/blob/main/inkling/results/provenance.json) for exact corpus manifests and batch orders):

| Path | Run ID | Base Model | Trainable Params | SHA256 (prefix) | Role in Paper |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `tml-d24-varloop/loopbridge-4x3-kvonly-12m/checkpoint-12m.pt` | `vl_lb_4_3_kvonly_12m` | TML-d24-varloop | **6.55M (0.025%, r=0)** | `e9ec592eb2e4e403` | **Agentic 4/3** (`tau^2` 75.4% matching 4/4 at 1.30x; BC+ 48.7% / `Conf@4` **61.2%** in 112s; Tables 3, 23, 24, 27, 28) |
| `tml-d24-varloop/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt` | `vl_lb_4_2_kvonly_12m` | TML-d24-varloop | **4.46M (0.017%, r=0)** | `fbcc7502a27076da` | **Frozen-Decoder 4/2** (5-Bench **69.6%**; BC+ 43.9% avg@2 / `Conf@4` **58.4%**; `tau^2` 73.0% at 1.63x; GPQA +2.4*; Tables 3, 5, 24, 27, 28) |
| `tml-d24-varloop/loopbridge-4x2-onpolicy-24m/checkpoint-24m.pt` | `vl_lb_4_2_onpolicy_24m` | TML-d24-varloop | **66.8M (0.25%, merged LoRA)** | `f73d1726f70da812` | **Single-Turn 4/2 (+LoRA)** (`top_p=1.0` 3-task avg **72.6%**, **+5.3*** vs 2/2; GPQA `Maj@8` **83.8%** in 57s; Tables 3, 23, 24) |
| `tml-d24-varloop/loopbridge-4x1-v8-hybrid-24m/checkpoint-24m.pt` | `vl_lb_4_1_v8_hybrid_jsd03` | TML-d24-varloop | **61.0M (0.23%, merged LoRA)** | `e37b33c428a60b3b` | **Stage-1 / Flagship 4/1 (`v8`)** (SWE-bench Stage-1 **71.6%**; `top_p=1.0` avg **53.2%**, **+16.1*** vs 1/1; BC+ **39.5%** +12.4*; `tau^2` **60.6%** +10.2*; Tables 1, 3, 23, 27, 28, 30) |
| `tml-d24-varloop/loopbridge-4x1-24m/checkpoint-24m.pt` | `vl_lb_4_1_24m` | TML-d24-varloop | 35.1M (0.13%, merged LoRA) | `0bf91107c1d9f290` | Controlled `v3` 4/1 baseline (source-order `v3`: 48.2% ST, 38.7% BC+, 61.6% `tau^2`; Table 23) |
| `tml-d24-varloop/loopbridge-3x1-24m/checkpoint-24m.pt` | `vl_lb_3_1_24m` | TML-d24-varloop | **34.6M (0.13%, merged LoRA)** | `e5a6c535300a5c15` | Controlled `v3` 3/1 baseline (source-order `v3`: 50.0% 5-Bench, +5.31* vs Distilled 1/1; `top_p=1.0` 49.1%; Tables 23, 24, 27, 28) |
| `tml-d24-varloop/loopbridge-4x2-v7-vonly-32m/checkpoint-32m.pt` | `vl_lb_4_2_v7_vonly_fkl` | TML-d24-varloop | 64.6M (0.24%, V-only) | `473b789c7ce1665f` | Frozen-Key (`--freeze-key-maps`) 4/2 ablation (GPQA 80.8%, GW 58.4%, MRCR 76.9%; Tables 23, 32) |
| `tml-d24-varloop/loopbridge-4x3-v8-vonly-24m/checkpoint-24m.pt` | `vl_lb_4_3_v8_vonly_fkl` | TML-d24-varloop | 65.7M (0.25%, V-only) | `5fc1a1220d642ff8` | Frozen-Key (`--freeze-key-maps`) 4/3 NoPE key-drift recovery (MRCR 86.9%, GW 64.0%, GPQA 81.9%; Table 23) |
| `tml-d24-varloop/loopbridge-5x3-kvonly-12m/checkpoint-12m.pt` | `vl_lb_5_3_kvonly_12m` | TML-d24-varloop | 8.13M (0.031%, r=0) | `962dc8cf2584ff41` | `m=5` OOD prefill saturation boundary control (Tables 23, 24c, 27b, 28b) |
| `tml-d24-varloop/loopbridge-4x3-onpolicy-12m/checkpoint-12m.pt` | `vl_lb_4_3_onpolicy_12m` | TML-d24-varloop | 68.9M (0.26%, merged LoRA) | `887c8090bf410c5b` | Unfrozen-Key `n=3` LoRA diagnostic (MRCR 82.2% < 84.6% `r=0` < 86.9% V-only; Table 23) |
| `tml-d24-varloop/loopbridge-univ-0synth-18m/checkpoint-18m.pt` | `vl_lb_universal_kvonly_nosynth_18m` | TML-d24-varloop | 11.0M (0.042%, r=0) | `c97e2b9c98761b88` | Appendix N `0%-synth` multi-depth universal adapter (4/3, 4/2, 3/2; Tables 23, 24a, 27b) |
| `tml-d24-varloop/loopbridge-3x2-v2-48m/checkpoint-48m.pt` | `vl_lb_3_2_v2_48m` | TML-d24-varloop | 65.8M (0.25%) | `c4f4417a452f2613` | Appendix N 48M `v2` hybrid `3/2` control (Table 24c; `v2` corpus manifest pending release) |
| `tml-d24-varloop/loopbridge-3x1-v2-48m/checkpoint-48m.pt` | `vl_lb_3_1_v2_48m` | TML-d24-varloop | 60.5M (0.23%) | `4402b447089758fa` | Appendix N 48M `v2` hybrid `3/1` control (Table 24c; `v2` corpus manifest pending release) |
| `inkling-2-mini/loopbridge-3x2-24m/checkpoint-24m.pt` | `lb_3_2_24m` | Inkling-2-Mini | 39.9M (0.15%) | `9720a0317bdaddc5` | Fixed-3 single-turn collapse rescue (`2.2% -> 57.7%`, `+5.7*` vs Distilled 2/2; Tables 5, 25a) |
| `inkling-2-mini/loopbridge-3x2-v2-48m/checkpoint-48m.pt` | `mini_lb_3_2_v2_48m` | Inkling-2-Mini | 65.8M (0.25%) | `64882be307449156` | Fixed-3 48M `v4-GKD` hybrid `3/2` (`58.3%` @1; Table 25b) |
| `inkling-2-mini/loopbridge-3x1-24m/checkpoint-24m.pt` | `lb_3_1_24m` | Inkling-2-Mini | 34.6M (0.13%) | `89b03efc2dc6c9b0` | Fixed-3 controlled 24M `3/1` (Table 25b) |

## Ouro Dense Looped Transformers (1.4B–2.6B)

| Path | Run ID | Base Model | SHA256 (prefix) | Role in Paper |
| :--- | :--- | :--- | :--- | :--- |
| `ouro-2.6b/loopbridge/checkpoint-48m.pt` | `X26-a-universal` | Ouro-2.6B | `73b9c888e3bdb978` | per-loop caches (`m, n <= 4`, main method: +14.0 at 4/1, +5.4 at 4/2; Tables 4, 5) |
| `ouro-2.6b/loopbridge-wide/checkpoint-48m.pt` | `X26-a-wide` | Ouro-2.6B | `67ca5353748f858b` | per-loop caches (`m in {1,2,3,4,6,8,12,16}`, `n <= 4`; Table 10) |
| `ouro-2.6b/loopbridge-onecache/checkpoint-48m.pt` | `X26-S-universal` | Ouro-2.6B | `ea0595f82e8b5f5d` | one shared prompt cache (`m, n <= 4`; Table 21) |
| `ouro-2.6b-thinking/loopbridge/checkpoint-48m.pt` | `T26-a-universal` | Ouro-2.6B-Thinking | `e7a2b0d7a9a62430` | per-loop caches (`m, n <= 4`, 2.0x batched GSM8K; Tables 17, 19) |
| `ouro-2.6b-thinking/loopbridge-onecache/checkpoint-48m.pt` | `T26-S-universal` | Ouro-2.6B-Thinking | `765c827bebb883cd` | one shared prompt cache (`m, n <= 4`; Table 16) |
| `ouro-1.4b/loopbridge/checkpoint-48m.pt` | `O14-a-universal` | Ouro-1.4B | `da954eaab494147c` | per-loop caches (`m, n <= 4`; Table 15) |
| `ouro-1.4b/loopbridge-onecache/checkpoint-48m.pt` | `O14-S-universal` | Ouro-1.4B | `6c5b5ca5cc00893b` | one shared prompt cache (`m, n <= 4`; Table 16) |
| `ouro-1.4b-thinking/loopbridge-onecache/checkpoint-48m.pt` | `T14-S-universal` | Ouro-1.4B-Thinking | `4e5dcc0720d0d3cd` | one shared prompt cache (`m, n <= 4`; Table 16) |

## Quick Download

**Hugging Face (recommended):**
```bash
pip install -U huggingface_hub
hf download yanghu819/LoopBridge --local-dir ./checkpoints
```

**ModelScope mirror (Mainland China):**
```bash
pip install modelscope
modelscope download --model torushy/LoopBridge --local_dir ./checkpoints
```

Verify integrity after downloading:

```bash
cd ./checkpoints && sha256sum -c SHA256SUMS.txt
```
