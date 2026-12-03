<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="LoopBridge: Should Prefill and Decode Loop Equally?" src="docs/assets/hero-light.svg" width="100%">
</picture>

<br/>

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-EB6834?style=flat&logo=adobeacrobatreader&logoColor=white)](paper/loopbridge.pdf)
[![Hugging Face Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/yanghu819/LoopBridge)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/yanghu819/LoopBridge-Data)
[![ModelScope Checkpoints](https://img.shields.io/badge/ModelScope-Checkpoints-624AFF?style=flat)](https://modelscope.cn/models/torushy/LoopBridge)
[![ModelScope Dataset](https://img.shields.io/badge/ModelScope-Dataset-624AFF?style=flat)](https://modelscope.cn/datasets/torushy/LoopBridge-Data)
[![Reproducibility](https://img.shields.io/badge/Reproducible-0--diff%20verified-0F766E?style=flat&logo=checkmarx&logoColor=white)](REPRODUCE.md)
[![Python 3.12](https://img.shields.io/badge/Python-3.12%20%C2%B7%20PyTorch-334155?style=flat&logo=pytorch&logoColor=white)](environments/ouro/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat)](LICENSE)

[**Paper PDF**](paper/loopbridge.pdf) · [**Checkpoints (HF**](https://huggingface.co/yanghu819/LoopBridge) / [**ModelScope)**](https://modelscope.cn/models/torushy/LoopBridge) · [**Data (HF**](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) / [**ModelScope)**](https://modelscope.cn/datasets/torushy/LoopBridge-Data) · [**Results**](#results) · [**How It Works**](#how-loopbridge-works) · [**Quick Start**](#quick-start) · [**Reproduce**](REPRODUCE.md) · [**Citation**](#citation)

</div>

<br/>

Looped (recurrent-depth) language models reuse one block of layers for the same number of loops during prefill and decode. Yet generation is heavily asymmetric: at batch 1, prefill reads the prompt once in parallel (**<3%** of wall time), while decoding steps token by token (**>97%**).

**LoopBridge** unties prefill depth (*m*) from decode depth (*n* < *m*) with a lightweight adapter (**2.4%** on Ouro-2.6B; **0.017–0.25%** on 26.4B sparse-MoE looped models) that combines cache-foldable prompt KV maps (and optional decoder LoRA). It serves every trained (*m*, *n*) pair, preserves long-context retrieval up to 256K–1M tokens, and **folds once into the prompt KV cache at prefill**—keeping Original *n*/*n*'s per-token decode speed intact in both custom PyTorch runners and Thinking Machines' Day-0 vLLM engine.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/teaser_horizontal_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/teaser_horizontal.png">
    <img src="docs/assets/teaser_horizontal.png" alt="LoopBridge: Asymmetric looping (m/n) shifts the accuracy-speed Pareto frontier across benchmark averages on 26.4B sparse-MoE and 2.6B dense models" width="98%">
  </picture>
  <br/>
  <sub><b>Asymmetric looping (<i>m</i>/<i>n</i>, <i>m</i> &gt; <i>n</i>) shifts the accuracy–speed Pareto frontier across benchmark averages</b> (single GPU; dotted line: Original 4/4 ceiling at 1.0×; higher speedup = lower inference cost; up &amp; right = better). (a) <b>26.4B Single-Turn (<code>n ≤ 2</code>, 3-Bench Avg)</b> (<code>TML-d24-varloop</code>, unified official uncapped <code>top_p=1.0</code> avg@4: GPQA, GraphWalks 256K, MRCR 512K vs. isolated 128K B=4 decode speedup): 4/2 (+LoRA) lifts 2/2 by <b>+5.3*</b> at <b>1.73×</b> and 4/1 (+LoRA) lifts 1/1 by <b>+16.1*</b> at <b>2.72×</b>. (b) <b>26.4B Multi-Turn Agents (<code>n ≤ 3</code>, 2-Bench Avg)</b> (BrowseComp-Plus avg@2 &amp; τ²-bench avg@4; 29,944 episodes vs. geometric-mean wall speedup): <code>r=0</code> 4/3 matches 4/4 (62.0% vs. 62.1%) at <b>1.32×</b>, <code>r=0</code> 4/2 gains <b>+3.2</b> at <b>1.82×</b>, and 4/1 (+LoRA) gains <b>+11.3</b> at <b>2.09×</b>. (c) <b>2.6B Dense Ouro (<code>n ≤ 2</code>, 11-Bench Avg)</b> vs. E2E decode speedup: 4/2 gains <b>+5.4</b> at <b>2.12×</b> (2.0× wall) and 4/1 gains <b>+14.0</b> at <b>4.11×</b> (3.1× wall). Native 3/3 saturates at 97–99% of 4/4 on (a,c); full 1/1–4/4 tables below.</sub>
</p>

---

## Results

Every number below is recomputed directly from released per-item scores and timing logs via [`inkling/make_figs.py`](inkling/make_figs.py) (26.4B sparse-MoE) and [`ouro/scripts/paper_numbers.py`](ouro/scripts/paper_numbers.py) (Ouro; `0 printed values differ`).

### 26.4B Sparse-MoE Looped Models in Day-0 vLLM (`TML-d24-varloop` & `Inkling-2-Mini`)

Evaluated in Thinking Machines' Day-0 vLLM engine under their exact unified uncapped **`T=1.0, top_p=1.0, avg@4`** protocol (`GPQA Diamond` 198×4, `GraphWalks BFS 256K` 100×4, `MRCR v2 8n 256K–512K` 100×4; all 18/18 published official cards verified to **`+0.06 pp`** mean signed Δ across `n ≥ 2` in `inkling/results/eval_official_align_topp1.json`):

<p align="center">
  <img src="paper/figs/fig_inkling_main.png" alt="26.4B Inkling-2 unified official top_p=1.0 single-turn Pareto frontier in Day-0 vLLM" width="98%">
  <br/>
  <sub><b>26.4B Inkling-2 per-benchmark breakdown on unified official <code>top_p=1.0</code> avg@4 (single GPU; *95% clustered paired CI excludes zero vs. equal-<i>n</i> Original).</b> (a) <b><code>n=2</code> (1.73× isolated 128K B=4 decode):</b> <code>r=0</code> KV-only lifts GPQA by <b>+2.4*</b>, while statically merged decode LoRA boosts GraphWalks 256K by <b>+5.2*</b> and MRCR 512K by <b>+8.7*</b> (<b>+5.3*</b> 3-bench avg). (b) <b><code>n=1</code> (2.72× isolated 128K B=4 decode):</b> LoopBridge 4/1 (+LoRA) lifts all 3 tasks (<b>+3.2</b> GPQA, <b>+29.8*</b> GW 256K, <b>+15.3*</b> MRCR 512K; <b>+16.1*</b> avg).</sub>
</p>

| Model (`TML-d24-varloop`) | *m*/*n* | GPQA | GW 256K | MRCR 512K | 3-Bench Avg [128K Dec.] | BrowseComp-Plus avg@2 (Judge / Lat / Spd) | τ²-bench 235B avg@4 (Pass / Lat / Spd) |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Original (official native) | 4/4 | 82.6 | 65.2 | 95.5 | 81.1 [1.00×] | 49.4% / 104.6 s / 1.00× | 74.7% / 13.7 s [1.00×] |
| Original (official native) | 3/3 | **83.5** | 62.2 | **90.1** | **78.6** [**1.27×**] | 48.4% / **76.4 s / 1.37×** | 73.7% / 10.7 s [1.29×] |
| **LoopBridge KV-Only (`r=0`)** | **4/3** | 82.6 | **62.4** | 84.6 | 76.5 [**1.27×**] | **48.7%** / 77.7 s / 1.35× | **75.4%** / **10.6 s [1.30×]** |
| Original (official native) | 2/2 | 78.3 | 55.5 | 68.2 | 67.3 [1.72×] | 40.5% / 53.5 s / 1.95× | 70.0% / 8.3 s [1.65×] |
| **LoopBridge KV-Only (`r=0`)** | **4/2** | **80.7\*** | 57.2 | 70.6 | 69.5 [**1.73×**] | 43.9%\* / **51.7 s / 2.02×** | **73.0%** / 8.4 s [1.63×] |
| **LoopBridge (+merged LoRA)** | **4/2** | 80.2 | **60.7\*** | **76.9\*** | **72.6\*** [**1.73×**] | **44.0%\*** / 52.2 s / 2.00× | 71.9% / **8.2 s [1.68×]** |
| Original (official native) | 1/1 | 69.6 | 20.2 | 21.5 | 37.1 [2.68×] | 27.1% / 42.0 s / 2.49× | 50.5% / **7.8 s [1.76×]** |
| **LoopBridge (+merged LoRA)** | **4/1** | **72.7** | **50.0\*** | **36.8\*** | **53.2\*** [**2.72×**] | **39.5%\*** / **39.3 s / 2.66×** | **60.6%\*** / 8.4 s [1.64×] |
| **LoopBridge (+merged LoRA)** | **3/1** | 71.1 | 42.8\* | 33.4\* | 49.1\* [2.71×] | 38.7%\* / 40.6 s / 2.58× | 60.4%\* / 8.2 s [1.68×] |

<sub><i>*95% task-clustered paired bootstrap CI excludes zero vs. equal-<i>n</i> Original. Zero missing cells or single-seed footnotes: [128K Dec.] reports strictly isolated 3-repeat single-GPU 128K B=4 decode speedup vs. 4/4 (merged LoRA matches <code>r=0</code> to &lt;0.3%). Every BrowseComp-Plus row is full N=830×2 avg@2 = 1,660 episodes (10 core arms = 16,600 episodes, 0 parse errors; <code>Inkling-2-Mini 3/3</code> hits <b>52.5%</b> vs. published o3 BM25 <b>49.3%</b>). All agentic LoopBridge rows use live single-GPU vLLM <b>Dual-View Shadow APC (Policy I-exact)</b> (94–96% APC).</i></sub>

<p align="center">
  <img src="paper/figs/fig_mrcr_decay.png" alt="Long-context effective capacity decay on MRCR v2 8-needle from 16K to 512K tokens" width="94%">
  <br/>
  <sub><b>Long-context effective capacity decay (MRCR v2 8-needle, 16K–512K, unified <code>top_p=1.0</code>).</b> Symmetric Original 2/2 drops off a cliff past 128K (92.8% → 68.2%) and Original 1/1 collapses across all lengths (71.6% → 21.5%), whereas deep prefill flattens decay: <b>LB 4/2 (+LoRA)</b> extends ≥90% accuracy <b>2×</b> to 256K (92.6%, 0.0% trunc.) and adds <b>+8.7*</b> at 512K, while <b>LB 4/1 (+LoRA)</b> (controlled <code>v3</code> curve across 16K–512K, 31.9% at 512K; Table 1's promoted <code>v8</code> checkpoint reaches <b>36.8%</b>, <b>+15.3*</b> at 512K) extends effective <code>n=1</code> context <b>4×</b> (74.9% at 64K–128K vs. 1/1's 71.6% at 16K–32K; <b>+21.9*</b> at 64K–128K).</sub>
</p>

<p align="center">
  <img src="paper/figs/fig_tts_pareto.png" alt="Parallel test-time scaling x LoopBridge on GPQA Diamond (Maj@1..8) and BrowseComp-Plus (SymConf@1..4)" width="96%">
  <br/>
  <sub><b>Parallel test-time scaling × LoopBridge on 26.4B <code>TML-d24-varloop</code> (single GPU, <code>T=1.0, top_p=1.0</code>; exact unbiased C(S,k) curves vs. parallel wall-clock <code>E[max L]</code>).</b> (a) <b>GPQA Diamond (<code>Maj@1→8</code>, N=198, S=8, 0.0% trunc. on 4/4, 2/2, 4/2; 0.19% on 4/1):</b> symmetric Original 2/2 hits a ceiling at <code>Maj@8</code> (81.3%, below 4/4 <code>Maj@1</code> 81.9%), whereas deep prefill unlocks scalable test-time diversity—<code>LB 4/2 (+LoRA) Maj@3</code> hits <b>82.0%</b> in 37 s (beating 4/4 <code>Maj@1</code> in 38 s) and <code>Maj@8</code> hits <b>83.8%</b> in 57 s (<b>+2.5*</b> vs. 2/2, matching 4/4 <code>Maj@4</code> in 72 s). (b) <b>BrowseComp-Plus (<code>SymConf@1→4</code>, N=830, zero external verifier):</b> <code>r=0 LB 4/2 @4</code> hits <b>58.4%</b> (beating 4/4 @2's 57.5% in less GPU time [203 vs. 208 s] and <b>1.71×</b> faster wall [74 vs. 127 s], <b>+3.1*</b> vs. 2/2 @4), and <code>r=0 LB 4/3 @4</code> pushes the ceiling to <b>61.2%</b> in 112 s (<b>+3.7*</b> vs. 4/4 @2, <code>p=0.0048</code>; matching 4/4 @3's 61.7% in 139 s, <b>1.24×</b> faster).</sub>
</p>

- **Clean Specialization (`r=0` KV Bridge vs. Statically Merged LoRA) & Operating Regime (`n ≤ 2`):** On **multi-turn agents at `n ≥ 2`**, the ultra-compact **`0.017–0.025%` (`4.46–6.55M` params) frozen-decoder KV bridge (`r=0`, zero base-weight edits)** alone suffices—preserving post-trained tool-use behavior without weight drift (e.g., `r=0` LB 4/2 edges LoRA 4/2 on `τ²-bench` 73.0% vs. 71.9% and ties it on BrowseComp-Plus avg@2 43.9% vs. 44.0%, `p=0.90`). Across both Ouro-2.6B and `TML-d24-varloop`, native `3/3` already reaches `97–99%` of `4/4` (leaving `~1–2.5 pp` headroom), making **`n ≤ 2` (`m = 4`)** LoopBridge's high-ROI sweet spot (`+5.3` to `+14.0 pp` at `1.7–4.1×` speed), while `n = 3` can bypass the adapter on single-turn long-context (zero-parameter `TF 4/3 Anchored` recovers `88.7%` MRCR / `78.4%` avg matching `3/3`, confirming `<=52K` NoPE key drift in trained `4/3`; on `τ²-bench`, `r=0` LB 4/3 matches full 4/4 at `1.30×`). On **single-turn long-context `n=2`, un-gated `n=1`, and fixed-depth backbones** (Ouro-2.6B, `Inkling-2-Mini`), adding statically merged decode LoRA boosts accuracy with **`<0.3%` E2E latency difference** (verified live: 11.37 vs. 11.40 s at 128K 5-turn).
- **Exact `m = 4` Optimum:** Pushing prefill past the pretrained loop horizon (`m = 5`) degrades long-context and agentic accuracy across both Original `5/5` (GW `65.2 → 63.2%`, MRCR `95.5 → 92.2%`) and LB `5/3` (GW `62.4 → 60.1%`, BC+ `48.8 → 46.6%`, `τ²` `75.4 → 74.8%`).
- **All verified 26.4B & Ouro checkpoints** are released on [Hugging Face](https://huggingface.co/yanghu819/LoopBridge) and [ModelScope](https://modelscope.cn/models/torushy/LoopBridge).

<details>
<summary><b>Appendix Controls &amp; Diagnostic Sweeps (65K-cap 31-arm 5×avg@4 = 133,424 rollouts, tied-KD controls, 2×2 factorials &amp; 512–256K decode curve)</b></summary>
<br/>

| Backbone (26.4B MoE) | Method | Params | GPQA | LCB v6 | MRCR 512K | GW 256K | LBv2 1M | 3-Long | 5-Bench | vLLM Decode (`256K B=2`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TML-d24-varloop` (`@4`) | Original 4/4 (ceiling) | 0 | 82.6 | 76.7 | 94.0 | 56.3 | 64.9 | 71.7 | 74.9 | 1.00× (232 tok/s) |
| `TML-d24-varloop` (`@4`) | Original 3/3 | 0 | 82.3 | 76.0 | 90.4 | 52.2 | 64.7 | 69.1 | 73.1 | 1.27× (294 tok/s) |
| `TML-d24-varloop` (`@4`) | KV-Only 3/3 (`m=3` native depth, `v5_t4`) | 4.98M‡ | **84.5** | **76.7** | 90.5 | 54.3 | 65.4 | 70.0 | **74.3** | 1.27× |
| `TML-d24-varloop` (`@4`) | TF 4/3 (Tail / Anchored) | 0 | 83.0 / 83.1 | 75.7 / 74.9 | 91.0 / **93.4** | 50.9 / 52.0 | 65.9 / 66.5 | 69.2 / **70.6** | 73.3 / 74.0 | 1.27× (295 tok/s) |
| `TML-d24-varloop` (`@4`) | **LoopBridge 4/3 KV-Only (`0%-synth`, `r=0`)** | **6.55M** | 82.2 | 75.7 | 88.2 | 54.5 | **66.8** | 69.8 | 73.5 | **1.27×** |
| `TML-d24-varloop` (`@4`) | **Universal 4/3 KV-Only (`0%-synth`, 1 wt)** | **11.0M§** | 83.2 | 74.9 | 90.8 | **54.6** | 65.8 | 70.4 | 73.8 | **1.27×** |
| `TML-d24-varloop` (`@4`) | **LoopBridge 4/3 KV+AttnRes+JSD (18M, `r=0`)** | **6.76M** | 83.1 | 76.4 | 91.4 | 52.2 | 66.0 | 69.9 | 73.8 | **1.27×** |
| `TML-d24-varloop` (`@4`) | **LoopBridge 4/3 KV-Only (`r=0`, 25 MiB)** | **6.55M** | 82.4 | 76.4 | 91.7 | 54.5 | 65.6 | 70.6 | 74.1 | **1.27× (296 tok/s)** |
| `TML-d24-varloop` (`@4`) | Original 2/2 | 0 | 81.1 | 68.3 | 72.6 | 50.5 | 61.7 | 61.6 | 66.9 | 1.74× (404 tok/s) |
| `TML-d24-varloop` (`@4`) | KV-Only 2/2 (`m=2`, matched `v5_onpolicy`, full-corpus) | 2.36M‡ | 80.7 | 66.7 | 76.7 | 48.6 | 62.2 | 62.5 | 67.0 | 1.74× |
| `TML-d24-varloop` (`@4`) | KV-Only 2/2 (`m=2`, `0%-synth`, `r=0`) | 2.36M‡ | 79.8 | 70.6 | 76.3 | 49.6 | 63.7 | 63.2 | 68.0 | 1.74× |
| `TML-d24-varloop` (`@4`) | Distilled 2/2 (`m=2`, matched `v5_onpolicy`, `r=64`, 5.8h) | 46.9M | 79.8 | **71.4** | 77.4 | **53.7** | 62.0 | 64.4 | 68.9 | 1.74× |
| `TML-d24-varloop` (`@4`) | Cross-Ridge 4/2 (124s, 0-grad MSE, `r=0`) | 4.46M | 60.6 | 53.9 | 79.0 | 48.1 | 62.2 | 63.1 | 60.7 | 1.75× |
| `TML-d24-varloop` (`@4`) | Procrustes 4/2 (121s, 0-grad 1→1 SVD, `r=0`) | 0.79M‡ | 80.9 | 70.4 | 76.1 | 51.2 | 63.1 | 63.5 | 68.4 | 1.75× |
| `TML-d24-varloop` (`@4`) | TF 4/2 (Anchored / Tail) | 0 | 81.2 / 80.6 | 69.1 / 67.9 | 77.7 / 78.9 | 51.8 / 52.1 | 62.4 / **64.9** | 64.0 / 65.3 | 68.4 / 68.9 | 1.74× (403 tok/s) |
| `TML-d24-varloop` (`@4`) | **Universal 4/2 KV-Only (`0%-synth`, 1 wt)** | **11.0M§** | **81.7** | 68.9 | 77.3 | 51.4 | 62.6 | 63.8 | 68.4 | **1.75×** |
| `TML-d24-varloop` (`@4`) | **LoopBridge 4/2 KV-Only (`0%-synth`, `r=0`)** | **4.46M** | 79.4 | 68.7 | 80.0 | 50.7 | 64.6 | 65.1 | 68.7 | **1.75×** |
| `TML-d24-varloop` (`@4`) | **LoopBridge 4/2 Full-LoRA (`r=64`, 12M twin)** | **40.6M** | 80.2 | 69.1 | 81.8 | 52.2 | 64.7 | 66.2 | 69.6 | **1.75×** |
| `TML-d24-varloop` (`@4`) | **LoopBridge 4/2 Full-LoRA (`r=128`, 24M twin)** | **66.8M** | **81.7** | 68.7 | **82.2** | 52.6 | 63.8 | 66.2 | **69.8** | **1.75×** |
| `TML-d24-varloop` (`@4`) | **LoopBridge 4/2 KV-Only (`r=0`, 17 MiB)** | **4.46M** | 80.9 | 69.4 | **82.2†** | 51.9 | 63.7 | 65.9† | 69.6† | **1.75× (406 tok/s)** |
| `TML-d24-varloop` (`@4`) | **Universal 3/2 KV-Only (`0%-synth`, 1 wt)** | **11.0M§** | 81.1 | 69.0 | 81.8 | 52.7 | 64.4 | **66.3\*** | **69.8\*** | **1.75× (25% less prefill)** |
| `TML-d24-varloop` (`@1`) | Orig 1/1 / TF 3/1 | 0 | 74.7 / 72.7 | 39.4 / 40.6 | 20.7 / 19.5 | 20.0 / 14.4 | 48.9 / 56.7 | 29.9 / 30.2 | 40.8 / 40.8 | 2.76× (642 tok/s) |
| `TML-d24-varloop` (`@4`) | Distilled 1/1 (24M ctrl) | 43.7M | 73.1 | 45.0 | 24.3 | 28.0 | 53.2 | 35.2 | 44.7 | 2.76× |
| `TML-d24-varloop` (`@4`) | LB 3/1, no KV / 1-pass KV (24M ablations) | 32.8 / 33.6M | **74.1** / 71.7 | 44.4 / 43.7 | 26.7 / 29.6 | 39.1 / **42.9** | 60.2 / **60.6** | 42.0 / **44.4** | 48.9 / 49.7 | 2.76× |
| `TML-d24-varloop` (`@4`) | **LoopBridge 3/1 (24M ctrl, 21% fewer params)** | **34.6M** | 73.7 | **45.4** | **31.4\*** | 39.0\* | **60.6\*** | 43.7\* | **50.0\*** | **2.76× (641 tok/s)** |
| `Inkling-2-Mini` (`@4`) | Original 3/3 (teacher, symmetric 57K cap) | 0 | 84.3 | 78.6 | 50.3 | 58.5 | 65.7 | 58.2 | 67.5 | 1.00× (295 tok/s) |
| `Inkling-2-Mini` (`@4`) | Distilled 2/2 (24M ctrl) | 47.4M | 81.1 | 65.0 | 17.1 | 39.6 | 57.4 | 38.0 | 52.0 | 1.36× (401 tok/s) |
| `Inkling-2-Mini` (`@4`) | **LoopBridge 3/2 (24M ctrl, 16% fewer params)** | **39.9M** | 81.1 | **65.4** | **28.8\*** | **50.7\*** | **62.7\*** | **47.4\*** | **57.7\*** | **1.37× (403 tok/s)** |
| `Inkling-2-Mini` (`@1`) | TF 3/2 Anchored (93.2% trunc collapse) | 0 | 3.0 | 2.9 | 0.2 | 0.0 | 4.8 | 1.7 | 2.2 | 1.37× |
| `Inkling-2-Mini` (`@1`) | Orig 2/2 / TF 3/2 Tail / Procrustes 3/2 (GPQA) | 0 / 0 / 0.79M‡ | 5.6 / 5.6 / 11.1 | – | – | – | – | – | – | 1.37× |
| `Inkling-2-Mini` (`@1`) | **LoopBridge 3/2 v2 (48M hybrid, `r=128`)** | **65.8M** | **82.8** | **66.9** | **29.9** | 49.0 | **63.0** | **47.3** | **58.3** | **1.37× (403 tok/s)** |

<sub><i>(`@4`): 31 archived full 5×avg@4 arms = 133,424 rollouts (24 variable-depth n≥2 arms = 103,296; 3 Inkling-2-Mini arms = 12,912; 4 TML-varloop n=1 control/ablation arms = 17,216); TF 5/2 Anchored = 67.8%. §One single 11.01M (0.042%, 42.0 MiB fp32) 0%-synthetic multi-depth adapter trained 18M tokens (6M/cell) serves 4/3 (73.8%), 4/2 (68.4%), and 3/2 (69.8%, <code>+2.93 [+1.39, +4.46]</code> p=0.0004 and <code>+4.64 [+2.43, +6.91]</code> 3-Long p&lt;1e-4 vs Orig 2/2; <code>+1.79 [+0.42, +3.17]</code> p=0.013 vs 0%-nosynth KV-Only 2/2; <code>+2.34 [+0.60, +4.13]</code> LBv2 p=0.0072 vs Distilled 2/2) without reloading. ‡Non-identity active params (2.36M / 4.46M allocated in the 4-slot <code>ParameterDict</code> for <code>KV-Only 2/2</code>; 4.98M in the 6-slot <code>ParameterDict</code> for <code>KV-Only 3/3</code>; 0.79M non-identity [1.31M 1→1 slots] for anchored <code>Procrustes</code>). Matched LoRA twins: 12M <code>r=64 LB 4/2</code> (40.6M, 2.13h) and 24M <code>r=128 LB 4/2</code> (66.8M) tie <code>r=0 LB 4/2 KV</code> (<code>LoRA - KV</code>: <code>-0.03</code> p=0.98 and <code>+0.17</code> p=0.81). 2×2 causal factorial: <code>LB 4/2 KV</code> vs. matched <code>KV-Only 2/2</code> = <code>+2.65 [+1.14, +4.16]</code> 5-Bench (<code>p&lt;1e-3</code>); matched 12M <code>0% nosynth LB 4/2</code> vs. <code>KV-Only 2/2 0% nosynth</code> = directional <code>+0.70 [-0.93, +2.27]</code> (p=0.40; 3-Long <code>+1.90</code> p=0.12), exposing an <code>m × synth</code> interaction (<code>+1.96 pp</code>). †LoopBridge 4/2 KV-Only clears zero vs. Orig 2/2 under both 95% and strict k=3 Holm-Bonferroni 98.33% clustered CIs (<code>+2.78 [+0.82, +4.67]</code> 5-Bench, <code>+4.29 [+1.37, +7.18]</code> 3-Long, <code>+9.54 [+2.91, +16.49]</code> MRCR 512K) plus uncloned 1M LBv2 (<code>+1.99 [+0.25, +3.73]</code>; <code>+3.34 [+0.98, +5.78]</code> on strictly 13-gram-clean N=307). Controlled 24M sweeps at full 5×avg@4 (*95% CI, both <code>p&lt;1e-4</code>): <code>+5.70 [+4.10, +7.34]</code> 5-Bench / <code>+9.36 [+6.95, +11.84]</code> 3-Long on Mini 3/2; <code>+5.31 [+3.53, +7.14]</code> 5-Bench / <code>+8.50 [+5.83, +11.23]</code> 3-Long on VarLoop 3/1 (KV-map ladder: <code>48.9 → 49.7 → 50.0</code> 5-Bench; <code>26.7 → 29.6 → 31.4</code> MRCR, <code>+4.70 [+0.84, +8.53]</code>, p=0.017).</i></sub>

<p align="center">
  <img src="paper/figs/fig_inkling_speed.png" alt="Isolated single-GPU Day-0 vLLM pure decode speedup across 512 to 256K tokens" width="76%">
</p>
</details>

### Multi-Turn & Agentic Serving (`BrowseComp-Plus avg@2`, External `Qwen3-235B` `τ²-bench avg@4`, Isolated Single-GPU Live Systems)

In multi-turn chat and tool-use agents, turn *t*−1's shallow-decoded answer *A*<sub>*t*−1</sub> and tool observations *U*<sub>*t*</sub> repeatedly extend the prompt. We implement **Policy I-exact** (Global-3 Dual-View Shadow KV + clean-boundary Automatic Prefix Caching, adding exact `+(2n+1)/(2m+2)` static global-KV overhead = **`+30.0% / +50.0% / +70.0%`** for `4/1`, `4/2`, `4/3`, verified live by `nvidia-smi`: `36.1 / 60.6 / 79.2 GiB` static shadow over each arm's physical KV pool, yielding `184.5 / 209.1 / 219.8 GiB` vs. `148.8 GiB` startup VRAM) directly inside Day-0 vLLM on a single GPU. Across **29,944 full-scale agentic episodes** (**BrowseComp-Plus avg@2**: `830×2 × 10 arms = 16,600` core episodes, external `Qwen3-32B-FP8` blind judge, `0` parse errors; **τ²-bench avg@4**: `278×4 × 12 arms = 13,344` episodes powered by an independent frontier **`Qwen/Qwen3-235B-A22B-Instruct-2507-FP8`** user simulator & judge, `0` errors / `0` truncations) plus an isolated 8-GPU single-GPU-per-arm live vLLM hero matrix against unpatched `vllm serve`:

<p align="center">
  <img src="paper/figs/fig_multiturn_agentic.png" alt="Multi-turn and agentic Pareto frontier on BrowseComp-Plus avg@2, external Qwen3-235B tau2-bench avg@4, and 64K KV-bound hardware serving Pareto" width="98%">
  <br/>
  <sub><b>Full-scale agentic and live single-GPU hardware Pareto frontiers on 26.4B <code>TML-d24-varloop</code> (up &amp; right = higher accuracy &amp; faster speed; all official baselines strictly monotonic).</b> (a) <b>BrowseComp-Plus avg@2 (16,600 core episodes, external <code>Qwen3-32B-FP8</code> blind judge, 94–96% APC):</b> <code>Policy I-exact</code> strictly dominates Original <i>n/n</i> at <code>n ≤ 2</code>—<code>LB 4/1 (+LoRA)</code> gains <b>+12.4*</b> (<code>p&lt;1e-4</code>) at <b>2.66×</b> of 4/4 (faster than 1/1), and <code>r=0 LB 4/2</code> gains <b>+3.3*</b> (<code>p=0.0044</code>) at <b>2.02×</b> (tying LoRA 4/2 at 44.0%, <code>p=0.90</code>); at <code>n=3</code>, native 3/3 already reaches 98.0% of 4/4, so 4/3 matches 3/3 (48.7%). (b) <b>External <code>Qwen3-235B</code> τ²-bench avg@4 (13,344 episodes, 0 errors/truncations, 96% APC):</b> <code>Policy I-exact</code> improves over Original at every depth—<code>LB 4/1 (+LoRA)</code> gains <b>+10.2*</b> (<code>p&lt;1e-4</code>, <b>1.64×</b>), <code>r=0 LB 4/2</code> gains <b>+3.1</b> (<code>p=0.061</code>, 97.7% of 4/4 at <b>1.63×</b>), and <code>r=0 LB 4/3</code> reaches <b>75.4%</b>, matching full Original 4/4 (74.7%, <code>p=0.75</code>) at <b>1.30×</b> speed. (c) <b>Iso-quality 64K hardware serving Pareto (<code>B=1→8</code>, single GPU):</b> Original 2/2 fails both quality SLAs (τ² 70.0%, 256K MRCR 87.5%), leaving <code>r=0 LB 4/2</code> (73.0% / 92.6%) as the unique SLA-compliant curve on the <code>n=2</code> frontier (<b>1,358</b> tok/s/GPU at <b>170</b> tok/s/user, <b>+72%</b> on both axes vs. 4/4), while <code>LB 4/1</code> shifts both axes <b>2.69×</b> (<b>2,118</b> tok/s/GPU at <b>265</b> tok/s/user).</sub>
</p>

<p align="center">
  <img src="paper/figs/fig_hardware_pareto.png" alt="Hardware serving Pareto frontier (TPS/GPU vs TPS/User) at 4K B=1..64 and KV-bound 64K B=1..8 with <=80 GiB VRAM verification" width="94%">
  <br/>
  <sub><b>Hardware serving Pareto frontier (<code>TPS/GPU</code> vs. <code>TPS/User</code>, single GPU) &amp; ≤80 GiB memory-budget verification.</b> (a) At <b>4K (<code>B=1→64</code>)</b>, <code>r=0 LB 4/2</code> matches Original 2/2 to &lt;0.4% (7,593 vs. 7,619 tok/s/GPU at 119 tok/s/user), delivering <b>4.04×</b> GPU throughput over Original 4/4 at equal ~118 tok/s/user, while <code>LB 4/1</code> reaches <b>11,278 tok/s/GPU @ 176 tok/s/user</b> (<b>2.51×</b> both axes). (b) At <b>64K KV-bound (<code>B=1→8</code>)</b>, <code>LB 4/1</code> pushes both axes <b>2.69×</b>. Under an <b>≤80 GiB VRAM budget</b> (live <code>nvidia-smi</code>), single-turn <code>LB 4/2</code> uses <b>69.1 GiB</b> (0.0 GiB extra VRAM, 128K B=1 1.77× faster) and multi-turn <code>Policy I-exact</code> uses <b>73.6 GiB</b> (+50.0% static shadow).</sub>
</p>

<p align="center">
  <img src="paper/figs/fig_cost_per_solved.png" alt="Total compute per solved agentic task on BrowseComp-Plus and tau2-bench" width="94%">
  <br/>
  <sub><b>Total compute per solved task (expected LLM-s / solved = mean LLM latency / solve rate; up &amp; left = higher accuracy at lower total cost).</b> Naive symmetric compression to Original 1/1 triggers a cost <i>U-turn</i>—costing <b>+18%</b> more per solved task than 2/2 on BrowseComp-Plus (155 vs. 132 s) and <b>+30%</b> more on τ²-bench (15.4 vs. 11.9 s)—whereas LoopBridge cuts compute-to-solve vs. Original 4/4 by <b>53%</b> on BrowseComp-Plus (<code>LB 4/1</code>: 100 vs. 212 s; <code>LB 4/2</code>: 118 s, −44%) and <b>37%</b> on τ²-bench (<code>LB 4/2</code>: 11.5 vs. 18.4 s; <code>LB 4/1</code>: 13.8 s, −25%).</sub>
</p>

### Ouro-2.6B (11-Benchmark Average & Batch-1 Serving)

| Method | Loops (*m*/*n*) | 11-Bench Avg | 3-Seed Mean | 800 CoT Acc | Throughput | Relative TPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original (Ouro) | 1/1 | 44.2 | — | 27.8% | 28.3 tok/s | 4.2× |
| Training-free | 4/1 | 28.7 | — | — | — | — |
| Distilled r16 / r80 (KD) | 1/1 | 49.5 / 49.3 | 49.6 / 49.2 | 34.2% | 26.6 tok/s | 3.9× |
| **LoopBridge (ours)** | **4/1** | **58.2** | **58.3 ± 0.1** | **45.0%** | **27.7 tok/s** | **4.1×** |
| Original (Ouro) | 2/2 | 63.7 | — | 57.1% | 13.6 tok/s | 2.0× |
| Distilled r16 / r80 (KD) | 2/2 | 66.2 / 65.5 | 66.1 / 65.6 | 59.2% | 13.6 tok/s | 2.0× |
| **LoopBridge (ours)** | **4/2** | **69.1** | **68.6 ± 0.4** | **62.5%** | **14.3 tok/s** | **2.1×** |
| Original (Ouro) | 4/4 | 71.9 | — | 69.1% | 6.7 tok/s | 1.0× |

<sub><i>11 benchmarks: MMLU, MMLU-Pro, BBH, ARC-C, HellaSwag, Winogrande, GSM8K, MATH-500 (zero-shot), HumanEval+, MBPP+, RULER-16K. 800 CoT: 200 timed requests each of GSM8K, MATH-500, BBH, MMLU-Pro on a single GPU (Distilled 800-CoT &amp; throughput columns show <code>r16</code>; <code>r80</code> achieves 32.4% at 26.7 tok/s for 1/1 and 59.0% at 14.1 tok/s for 2/2). LoopBridge 4/1 also leads a time-matched Original 1/1–2/2 mix by <b>+10.5</b> points, and keeps <b>+18.5 / +11.3</b> points at batch 32 continuous batching in 1.18× / 1.19× time.</i></sub>

### Ouro-2.6B-Thinking (8-Benchmark Average & Batch-16 Serving)

| Method | Loops (*m*/*n*) | 8-Bench Avg | GSM8K (b16) | Wall Time / Req | Throughput (b16) | Speedup vs 4/4 (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original (Ouro-Thinking) | 2/2 | 65.5 | 92.9% | 4.04 s | 232 tok/s | 1.9× |
| Distilled r16 (KD) | 2/2 | 67.6 | 91.8% | 3.79 s | 236 tok/s | 1.9× |
| **LoopBridge (ours)** | **4/2** | **70.7** | **94.6%** | **3.19 s** | **247 tok/s** | **2.0×** |
| Original (Ouro-Thinking) | 4/4 | 71.5 | 94.3% | 6.84 s | 122 tok/s | 1.0× |

- **Transfers across scales & families:** Works on **Ouro-1.4B** (`34.7 → 44.5` at 4/1; `44.2 ± 0.2` over 3 seeds vs `40.5` distilled) and **Lev looped decision models** (`+4.4` to `+7.5` at `n=1`; all 13/13 *m* > *n* pairs win).
- **Maps matter for long context:** Across 3 seeds on RULER-16K (4/1), LoopBridge scores **63.9 ± 1.0** vs **57.6 ± 1.6** for a parameter-matched rank-80 LoRA and **44.7 ± 4.4** for rank-16 LoRA.
- **Baselines are tuned:** Scaling the learning rate by `0.3×–3×` shifts Distilled baselines by at most **0.9** points; LoopBridge's weakest LR (`56.8`) stays far above the best distilled baseline (`49.5`).

---

## How LoopBridge Works

<p align="center">
  <img src="paper/figs/fig0_method.png" alt="LoopBridge architecture diagram" width="90%">
</p>

1. **Aligned cross-loop mapping.** The frozen backbone prefills the prompt with *m* loops. Decode loop *k* ∈ {1, …, *n*} reads prefill loop `max(m - n + k, 1)` through a complex rotary key scale *c*<sub>*k*</sub> (which commutes with RoPE) and a linear value map *W*<sub>*k*</sub>, plus a shared rank-16 decoder-only LoRA (**63.3M** trainable params = **2.4%** of Ouro-2.6B).
2. **Folded once at prefill (zero decode overhead).** Because *c*<sub>*k*</sub> commutes with RoPE and attention is linear in *V*, both maps fold once into the prompt KV caches right after prefill—matching Original *n*/*n*'s KV footprint and running standard single-call FlashAttention during decoding. *(A lighter one-cache variant shares only the last prefill loop to cut prompt KV memory by n×.)*
3. **One adapter for all (*m*, *n*) pairs.** Distilled from Original 4/4 via forward KL over 48M answer tokens while sampling (*m*, *n*) per micro-batch; at tied *n*/*n*, serving can bypass the adapter for exact Original accuracy.

```python
# LoopBridge core (timed folded form; full exact per-step equivalence in ouro/single_bank.py)
def prefill_and_fold(prompt, m, n):
    h = embed(prompt[:-1])
    for j in range(m):                                 # frozen backbone, m parallel loops
        for l in range(L):
            h, K[j][l], V[j][l] = blocks[l](h)
    for k in range(n):                                 # fold RoPE-commuting key scale & value map once
        j = max(m - n + k, 0)
        for l in range(L):
            Kp[k][l] = complex_mul(K[j][l], c[k][l])   # c_k commutes with RoPE
            Vp[k][l] = V[j][l] @ W[k][l].T
    return Kp, Vp

def decode_step(token, Kp, Vp, kv_ans, n):
    h = embed(token)
    for k in range(n):                                 # n fast decode loops (+ shared decoder LoRA)
        for l in range(L):
            h = blocks_lora[l](h, prompt_kv=(Kp[k][l], Vp[k][l]), answer_kv=kv_ans[k][l])
    return lm_head(h)
```

---

## Key Insights

<p align="center">
  <img src="paper/figs/fig_taskmap_domains.png" alt="Per-domain breakdown across all 16 prefill/decode pairs on Ouro-2.6B" width="96%">
  <br/>
  <sub><b>Per-domain 4×4 delta heatmaps (LoopBridge <i>m/n</i> − Original <i>n/n</i>, pp).</b> Warm upper-left cells (<i>m &gt; n</i>) show consistent gains—largest on knowledge (MMLU) and 16K retrieval (RULER-16K)—while cool lower-right cells (<i>m &lt; n</i>) show uniform drops.</sub>
</p>

<p align="center">
  <img src="paper/figs/fig_depth.png" alt="Prefill depth sweep up to m=16" width="96%">
  <br/>
  <sub><b>A few prefill loops suffice.</b> Across tasks, seeds, and even trainable prefill, gains saturate within 2–5 prefill loops (around pretrained depth <i>m</i> = 4) before drifting off-manifold.</sub>
</p>

<details>
<summary><b>More figures</b> (matched-budget causal controls, batch 1/8/32 frontiers, Ouro-2.6B-Thinking 4/2, and Lev decision models)</summary>
<br/>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="paper/figs/fig_inkling_controls.png" alt="Matched-budget causal controls on 26.4B Inkling-2" width="96%"><br/>
      <sub><b>26.4B matched-budget causal controls</b> (LoopBridge vs. Distilled &amp; 0-grad)</sub>
    </td>
    <td align="center" width="50%">
      <img src="paper/figs/fig_equal.png" alt="Ouro-2.6B-Thinking 4/2 per benchmark" width="98%"><br/>
      <sub><b>Ouro-2.6B-Thinking 4/2</b> across 8 benchmarks</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="paper/figs/fig_lev.png" alt="Lev looped decision models" width="98%"><br/>
      <sub><b>Lev decision models</b> (+4.4 to +7.5 at 1 decision loop)</sub>
    </td>
    <td align="center" width="50%">
      <img src="paper/figs/fig_batched.png" alt="More accuracy for the wall time across batch 1, batch 8, and batch 32" width="98%"><br/>
      <sub><b>Accuracy vs. wall time across batch 1, 8, and 32</b> (+10.5 / +9.8 / +12.4 over time-matched Original mix)</sub>
    </td>
  </tr>
</table>
</details>

---

## Quick Start

### 1. Code-only clone (`< 6 MB`)

The full repository (~1.0 GB) bundles per-item scores and provenance logs so every paper number can be verified offline. If you only want the code and paper:

```bash
git clone --filter=blob:none --no-checkout https://github.com/yanghu819/loopbridge
cd loopbridge && git sparse-checkout set --no-cone '/*' '!ouro/results' '!inkling/results' && git checkout main
```

### 2. Verify every paper number & figure on a CPU (~30s, full clone required)

```bash
git clone https://github.com/yanghu819/loopbridge && cd loopbridge

# Single-command zero-tolerance check of EVERY table cell & LaTeX provenance across the entire paper
uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro
# Expected final line: ALL PAPER-TO-REPO PROVENANCE & NUMBER CHECKS PASSED (0 DISCREPANCIES)!

# Redraw all 16 plotted paper figures (17 incl. Fig 8 pseudocode) & verify 26.4B sparse-MoE paired bootstrap 95% CIs
uv run --with numpy --with matplotlib python ouro/scripts/paper_figs.py
uv run --with numpy --with matplotlib python inkling/make_figs.py
```

### 3. Download released checkpoints & distillation data (Hugging Face & ModelScope)

All **24 core LoopBridge adapters** (8 Ouro + 16 26.4B sparse-MoE, including all Table 1 flagship checkpoints: `4/3 r=0`, `4/2 r=0`, `4/2 +LoRA`, `4/1 +LoRA (v8 hybrid & v3)`, `3/1 +LoRA`, `4/2 V-only`, `4/3 V-only`, `5/3 r=0`, `4/3 +LoRA`, and `Universal 0%-synth`, every file SHA256-verified) and all **9 dataset archives** (**6 GPQA-free, 13-gram-decontaminated 26.4B Inkling-2/VarLoop corpora** + **1 Ouro 48M training mix** [post-hoc 13-gram audited in Appendix G] + **2 Ouro evaluation sets** [`bench`, `bench-mini`]) are publicly hosted with byte-exact SHA256 parity on both **Hugging Face** and **ModelScope**:

- **Adapter Checkpoints (24):** [Hugging Face (`yanghu819/LoopBridge`)](https://huggingface.co/yanghu819/LoopBridge) · [ModelScope (`torushy/LoopBridge`)](https://modelscope.cn/models/torushy/LoopBridge) (`ouro-2.6b`, `ouro-2.6b-thinking`, `ouro-1.4b`, `ouro-1.4b-thinking`, `tml-d24-varloop`, `inkling-2-mini`)
- **Distillation & Eval Data (9):** [Hugging Face (`yanghu819/LoopBridge-Data`)](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) · [ModelScope (`torushy/LoopBridge-Data`)](https://modelscope.cn/datasets/torushy/LoopBridge-Data) (`mix-data-48m`, `bench`, `bench-mini`, `train-varloop-v5-onpolicy-t4`, `train-varloop-v5-t4`, `train-varloop-v5-nosynth-t4`, `train-varloop-v8-hybrid-t4`, `train-inkling-v3`, `train-mini-v4-gkd`)
- **Base Models (ModelScope / HF):** [Ouro-2.6B](https://modelscope.cn/models/bytedance-community/Ouro-2.6B) · [Ouro-2.6B-Thinking](https://modelscope.cn/models/bytedance-community/Ouro-2.6B-Thinking) · [Ouro-1.4B](https://modelscope.cn/models/bytedance-community/Ouro-1.4B) · [Ouro-1.4B-Thinking](https://modelscope.cn/models/bytedance-community/Ouro-1.4B-Thinking) · [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) · [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

```bash
# Hugging Face
pip install -U huggingface_hub
hf download yanghu819/LoopBridge --local-dir ./checkpoints
hf download --repo-type dataset yanghu819/LoopBridge-Data --local-dir ./loopbridge-data
for f in ./loopbridge-data/*.tar.gz; do tar -xzf "$f" -C ./loopbridge-data; done

# ModelScope mirror (Mainland China)
pip install modelscope
modelscope download --model torushy/LoopBridge --local_dir ./checkpoints
modelscope download --dataset torushy/LoopBridge-Data --local_dir ./loopbridge-data
for f in ./loopbridge-data/*.tar.gz; do tar -xzf "$f" -C ./loopbridge-data; done
```

### 4. Train & evaluate on GPUs

```bash
cd environments/ouro && uv sync --extra eval && cd ../..
```

See **[`REPRODUCE.md`](REPRODUCE.md)** for the full table/figure-to-script mapping, data preparation, training launchers, Day-0 vLLM 26.4B MoE evaluation commands, and continuous-batching benchmarks.

---

## Repository Layout

```text
loopbridge/
├── ouro/
│   ├── adapter_model.py        # LoopBridge adapter (RoPE-commuting key scales, value maps, decoder LoRA)
│   ├── single_bank.py          # Folded-cache & exact LSE-merged single-bank inference runners
│   ├── batched.py              # Batched forward KL distillation (LoopBridge & Distilled n/n baselines)
│   ├── train_batched.py        # Multi-GPU DDP training entrypoint
│   ├── model.py                # Frozen Ouro looped backbone & cache wrappers
│   ├── evaluate_bench.py       # RULER & HELMET evaluation runner
│   ├── lmeval_ouro.py          # lm-evaluation-harness integration & zero-shot Thinking tasks
│   ├── lev/                    # Lev looped decision-model untied training & LevBench evaluation
│   ├── scripts/                # paper_numbers.py, paper_figs.py, batch_requests.py, time_requests.py, provenance.py
│   ├── runs_scripts/           # Exact training & evaluation launchers for every Ouro run in the paper
│   └── results/                # Per-item scores (items/), timing (e2e/, throughput-sb4/), lev/, provenance/
├── inkling/
│   ├── model.py                # 26.4B sparse-MoE NoPE global-3 KV maps + decode LoRA + AttnRes adapters
│   ├── vllm_loopbridge.py      # Zero-overhead Day-0 vLLM integration (merged decode LoRA + prefill/multi-turn KV fold)
│   ├── train_inkling.py        # 8-GPU DDP length-bucketed KL / generalized JSD trainer
│   ├── prepare_data_v3.py      # Controlled 24M on-policy v3 distillation corpus builder (13-gram decontaminated)
│   ├── prepare_data_v4_gkd.py  # Hybrid verified SFT + on-policy OPD + 16K-52K v4 corpus builder
│   ├── prepare_official_exact.py # Official 256K-1M evaluation split builder (GPQA, LCB v6, MRCR, GraphWalks, LBv2)
│   ├── eval_vllm.py            # Multi-replica Day-0 vLLM official evaluator
│   ├── bench_vllm_timing.py    # Strictly isolated single-GPU SSE decode & E2E microbenchmark (512..256K)
│   ├── bench_b300_hero.py      # Isolated 8-GPU single-GPU-per-arm live vLLM systems & physical VRAM hero matrix (Policy I-exact)
│   ├── bench_multiturn_systems.py # Isolated single-GPU live Policy I-exact vs Policy R crossover grid
│   ├── eval_browsecomp_plus.py # Official BrowseComp-Plus avg@2 (N=830x2, 100K-doc BM25 + external Qwen3-32B-FP8 blind judge)
│   ├── eval_tau2_bench.py      # Official tau2-bench avg@4 (N=278x4, external Qwen3-235B user simulator & judge)
│   ├── scoring.py              # Exact official benchmark scorers (+ test_scorers.py, test_model.py, test_vllm_parity.py)
│   ├── audit_dark_memory_and_geometry.py # Reproducible split-half dark-memory CV (N=71/50), KV-map SVD geometry, & overlap audit
│   ├── verify_paper_numbers.py # Automated zero-tolerance paper-to-repo provenance & table cell verifier (1,424 checks)
│   ├── make_figs.py            # Recomputes 26.4B & multi-turn paired bootstrap CIs & draws Figures 3, 4, 12–17
│   ├── scripts/                # Portable launchers (train_flagship_arms, run_official_topp1, run_pareto_frontier_suite, run_gpqa_tts_pareto, browsecomp, tau2, hero)
│   ├── licenses/               # Third-party attribution notices for vLLM, BrowseComp-Plus, tau2-bench, MRCR/GW, LCB
│   └── results/                # Official top_p=1.0 align, MRCR decay, hardware Pareto, GPQA TTS, BrowseComp avg@2, Qwen3-235B tau2 avg@4, hero, provenance.json
├── paper/
│   ├── loopbridge.pdf          # Compiled 43-page arXiv preprint (<=8-page ACL main body + Appendices A-P)
│   ├── latex/                  # Single-source ACL LaTeX & bibliography
│   ├── figs/                   # All 16 plotted paper figures (17 total w/ Fig 8 pseudocode) & generated LaTeX tables
│   └── build_arxiv.py          # Reproducible arXiv tarball & PDF builder
├── environments/
│   ├── ouro/                   # Pinned uv environment (pyproject.toml, uv.lock)
│   └── inkling/                # 26.4B Day-0 vLLM & agentic evaluation requirements.txt
├── third_party/ouro/           # Ouro modeling code (Apache-2.0)
├── docs/                       # Release archive notes (ARCHIVE.md), deprecated arms/scripts (DEPRECATED.md), README assets
└── REPRODUCE.md                # End-to-end reproduction guide
```

> The tag `paper-arxiv` points to the exact commit that built [`paper/loopbridge.pdf`](paper/loopbridge.pdf) and all figures/tables. Details on archived checkpoints and pruned legacy branches/scripts are in [`docs/ARCHIVE.md`](docs/ARCHIVE.md) and [`docs/DEPRECATED.md`](docs/DEPRECATED.md).

---

## Citation

```bibtex
@misc{hu2026loopbridge,
  title  = {LoopBridge: Should Prefill and Decode Loop Equally?},
  author = {Hu, Yang},
  year   = {2026},
  url    = {https://github.com/yanghu819/loopbridge}
}
```

## License

Code is released under the [MIT License](LICENSE). Third-party modeling and benchmark code under `third_party/ouro/`, `ouro/licenses/`, and `inkling/licenses/` retain their respective upstream licenses (Apache-2.0 / MIT).
