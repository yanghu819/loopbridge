<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="LoopBridge: Deep Prefill, Shallow Decode for Efficient Looped Transformers" src="docs/assets/hero-light.svg" width="100%">
</picture>

<br/>

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-EB6834?style=flat&logo=adobeacrobatreader&logoColor=white)](paper/loopbridge.pdf)
[![Hugging Face Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/yanghu819/LoopBridge)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/yanghu819/LoopBridge-Data)
[![ModelScope Mirror](https://img.shields.io/badge/ModelScope-Mirror-624AFF?style=flat)](https://modelscope.cn/models/torushy/LoopBridge)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat)](LICENSE)

[**Paper**](paper/loopbridge.pdf) · [**Checkpoints (HF**](https://huggingface.co/yanghu819/LoopBridge) / [**MS)**](https://modelscope.cn/models/torushy/LoopBridge) · [**Data (HF**](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) / [**MS)**](https://modelscope.cn/datasets/torushy/LoopBridge-Data) · [**Results**](#core-results) · [**Method**](#how-it-works) · [**Quick Start**](#quick-start) · [**Reproduce**](REPRODUCE.md) · [**Citation**](#citation--license)

</div>

<br/>

Looped Transformers reuse a shared block for *n* loops per token, even though at batch 1 on Ouro-2.6B parallel prompt prefill averages **<3%** of reasoning wall time (4.7% on GSM8K alone) while sequential decode takes **>97%**. **LoopBridge** decouples prefill depth (*m*) from decode depth (*n* < *m*) via a linear prompt KV bridge folded once after prefill at zero bridge FLOPs per decode token, paired with merged decode LoRA only when decode depth is out of distribution or long single-turn rollouts use uncapped sampling, and **Dual-View Shadow APC** (`Policy I-exact`) for multi-turn vLLM prefix caching.

**Artifact status — open vs. pending:**
- **Directly verifiable today:** Full training, evaluation, and vLLM serving code ([`ouro/`](ouro/), [`inkling/`](inkling/), [`inkling/swebench/`](inkling/swebench/) including the custom minimal bash-only SWE runner, `ZGCM-1.5-Data` prefix/teacher rollout scripts, chunked-JSD trainer, and Dual-Graph wrapper, plus the standalone 8-page review manuscript in [`acl/`](acl/)), per-item scores and timing logs for **Ouro, Lev, 26.4B single-turn, BrowseComp-Plus, τ²-bench, and SWE-bench Verified** (4,500 per-item rows across all 9 Full-500 runs, `dev50_ids.json`, `historical_pilot155_ids.json`, `holm16_mcnemar.csv`, and verbatim `swebench==4.1.0` grader/error logs in [`inkling/results/swebench/`](inkling/results/swebench/)), the exact LongBench v2 / LCB / MRCR / GraphWalks 20-token-ID & 13-word overlap ID audit ([`inkling/results/longbench_v2_overlap_audit.json`](inkling/results/longbench_v2_overlap_audit.json)), the automated verifier (`inkling/verify_paper_numbers.py --with-ouro`, recomputing 2,656 assertions + Ouro statistics from per-item files), and **24 checkpoints + 9 datasets** (SHA256-verified) on [Hugging Face](https://huggingface.co/yanghu819/LoopBridge) and [ModelScope](https://modelscope.cn/models/torushy/LoopBridge).
- **Pending release approval / cluster export:** The 2 Stage-2 SWE checkpoints (`lb_4_1_agent_v10/checkpoint-11m.pt` [732.8 MB], `distilled_1_1_35m/stage2/checkpoint-11m.pt`), raw tokenized `mix_agentic_v10_onpolicy.jsonl` (reconstructible from MIT-licensed `zgcagi/ZGCM-1.5-Data` via `inkling/swebench/`), the 9-arm patch tarball (`~3 MB` compressed), per-turn cumulative `input_tokens` & Dev-50 per-item rows, and trained Lev adapter checkpoints (in private cold archive). See [`REPRODUCE.md`](REPRODUCE.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/teaser_horizontal_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/teaser_horizontal.png">
    <img src="docs/assets/teaser_horizontal.png" alt="LoopBridge shifts the accuracy-speed Pareto frontier across SWE-bench Verified, multi-turn search/tool agents, 26.4B single-turn, and 2.6B dense Ouro" width="98%">
  </picture>
  <br/>
  <sub><b>Asymmetric looping (<i>m</i>/<i>n</i>, <i>m</i> &gt; <i>n</i>) raises accuracy at native <i>n</i>-loop speed across coding agents, search/tool agents, single-turn tasks, and dense models</b> (single GPU-B in (a), single GPU-A in (b)–(d); up &amp; right = better). (a) <b>26.4B SWE-bench Verified</b> (Full 500; <code>4/1</code>: 3 eval seeds of 1 ckpt): symmetric <code>1/1</code> bends backward from token inflation, whereas <code>LB 4/1</code> hits <b>73.7 ± 0.4%</b> (<b>1.80×</b> vs. <code>3/3</code>, <b>2.33×</b> vs. <code>4/4</code>), beating equal-budget <code>Distilled 1/1</code> by <b>+8.3*</b> (<b>1.47×</b>). (b) <b>26.4B Search &amp; Tool Agents</b> (29,944 episodes, geom.-mean wall speedup): <code>r=0 4/3</code> matches <code>4/4</code> at <b>1.32×</b>, <code>4/2</code> <b>+3.2</b> at <b>1.82×</b>, <code>4/1</code> <b>+11.3</b> at <b>2.09×</b>. (c) <b>26.4B Single-Turn</b> (512K, 128K decode proxy†): <code>4/2</code> <b>+5.3*</b> at <b>1.73×†</b>, <code>4/1</code> <b>+16.1*</b> at <b>2.72×†</b>. (d) <b>2.6B Ouro</b> (11-Bench, 4-bench E2E tok/s; <code>3.1×</code> wall): <code>4/2</code> <b>+5.4</b> at <b>2.12×</b>, <code>4/1</code> <b>+14.0</b> at <b>4.11×</b>.</sub>
</p>

---

## Core Results

### Autonomous Software Engineering: SWE-bench Verified (Full 500 & Non-Dev-450 Outside Dev-50)

Evaluated on all **500 SWE-bench Verified** issues (`TML-d24-varloop-research`, custom minimal bash-only harness [`inkling/swebench/eval_swebench_minimal.py`](inkling/swebench/eval_swebench_minimal.py), `max_steps=250`, `262K` context, `T=1.0, top_p=1.0, reasoning_effort="high"`, append-only integer token IDs sustaining **98.2%–98.9% APC**, offline `swebench==4.1.0` grading components; 4,500 per-item rows, `dev50_ids.json`, `holm16_mcnemar.csv`, and verbatim grader logs in [`inkling/results/swebench/`](inkling/results/swebench/)). Chronologically, an earlier 60-step, 180K-context baseline pilot on all 500 issues informed the common 250-step limit before `Dev-50` guided configuration selection; we report both Full 500 and the 450 issues outside `Dev-50` (`Non-Dev-450`, archived as `Blind-450`). Symmetric `Original 1/1` produces `1.46×` as many output tokens per request-second as `2/2` (`280.6` vs. `192.4 tok/s`, `2.53×` vs. `4/4`) yet spends 130.0 steps / 52.7K tokens retrying failed edits (`187.7 s`, *slower* than `2/2` at `152.4 s`). On Full 500, only `LB 4/1 (Stage-2)` and `Original 3/3` sit on the empirical Pareto frontier (on Non-Dev-450, `4/4` edges `3/3` by one issue, forming a 3-point frontier).

| Method (`m/n`) | Full 500 | Non-Dev-450 | Δ vs. Dist. 1/1 (McNemar `p`) | Mean LLM s (vs. 3/3) | Time/Solved (Δ vs. 4/4) | ≥128K (`N=60`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original `4/4` | 75.80% | **76.22%** | +10.40\* (`2.08e-8`) | 256.9 s (`0.77×`) | 338.9 s (+0.0%) | **61.67%** |
| Original `3/3` | **76.20%** | 76.00% | +10.80\* (`6.42e-10`) | 197.9 s (`1.00×`) | 259.8 s (−23.4%) | 55.00% |
| Original `2/2` | 72.00% | 72.22% | +6.60\* (`8.10e-4`) | 152.4 s (`1.30×`) | 211.6 s (−37.6%) | 51.67% |
| Original `1/1` | 58.80% | 58.00% | −6.60\* (`6.10e-4`) | 187.7 s (`1.05×`) | 319.2 s (−5.8%) | 35.00% |
| Distilled `1/1` *(35M-token equal-budget, +28% params, 137.3 vs. 26.5 GPU-h, no LR sweep)* | 65.40% | 66.00% | — | 161.5 s (`1.23×`) | 247.0 s (−27.1%) | 35.00% (+0.0 pp) |
| LB `4/1` *(Stage-1, 24.02M JSD tok, no SWE-bench; 31.5% OpenCodeReasoning, 31.7% templates, ~4.6% APIGen, ~2.5% SWE-smith)* | 71.60% | 71.56% | +6.20\* (`6.39e-4`) | 132.5 s (`1.49×`) | 185.1 s (−45.4%) | 53.33% |
| LB `4/1` *(Stage-2, 3-Eval-Seed Mean ± SD)* | 73.67 ± 0.42% | 73.19 ± 0.46% | +8.27\* (all `p ≤ 1.09e-5`) | **110.0 ± 2.5 s (`1.80×`)** | **149.4 ± 4.0 s (−55.9%)** | 52.78 ± 5.09% |

<sub><i><b>Bold</b>: best per column. Stage-2 averages 3 evaluation seeds of one checkpoint (other rows: Seed 42; matched Seed-42 gain over <code>Distilled 1/1</code> is <code>+8.60* pp</code> on Full 500 and <code>+7.56* pp</code> on Blind-450, and post-hoc <code>Blind-308</code> excluding 142 pre-Stage-2 prototype issues yields <code>+7.47 pp</code>; paper Appendix P.2). All 16 single-seed comparisons vs. <code>Distilled 1/1</code> across Full 500 and Blind-450 survive Holm–Bonferroni correction (<code>p_adj ≤ 4.65e-3</code>; paper Table 30). Relative to <code>Original 3/3</code>, 3-seed <code>LB 4/1 (Stage-2)</code> retains <b>96.7%</b> of peak native accuracy (<code>−2.53 pp [−4.73, −0.33]</code>) at <b>1.80×</b> speed (<b>2.33×</b> vs. <code>4/4</code>) and <b>−42.5%</b> lower model-seconds/solved (<b>−55.9%</b> vs. <code>4/4</code>), and matches <code>Original 2/2</code> accuracy (3-seed <code>+1.67 pp [−0.54, +4.00]</code>, seed-42 <code>p=0.154</code>) at <code>1.38×</code> speed and <code>−29.4%</code> time/solved. Bucket <code>≥128K</code> groups tasks by reference <code>Orig 4/4</code> prompt length (binary <code>128K = 131,072</code> tokens, <code>N=60</code>). On the descriptive <code>Common-239</code> subset (the 239 issues solved by all 7 seed-42 arms, 47.8% of Full 500), <code>LB 4/1 (Stage-2)</code> cuts output from <code>37.4K</code> (<code>Orig 1/1</code>) / <code>28.7K</code> (<code>Distilled 1/1</code>) to <b>20.5K tokens (70.2 s)</b>, matching <code>Orig 4/4</code> (<code>19.6K</code>) at <code>2.56×</code> throughput. See <a href="docs/blog_swebench_v2.md">detailed SWE-bench write-up</a> and Section 5.2 / Appendix P of <a href="paper/loopbridge.pdf"><code>paper/loopbridge.pdf</code></a>.</i></sub>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="paper/figs/fig_swe_pareto_causal.png" alt="SWE-bench Verified Pareto frontier and reference 4/4 prompt-length scaling" width="99%"><br/>
      <sub><b>Full 500 Pareto Frontier &amp; Ref. 4/4 Prompt-Length Scaling</b> (<code>Distilled 1/1</code> gains <code>+0.0 pp</code> at <code>≥128K</code>; <code>LB 4/1</code> gains <code>+17.8 pp</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="paper/figs/fig_swe_mechanism_decomp.png" alt="SWE-bench Verified token-inflation tax and model-seconds per solved issue" width="99%"><br/>
      <sub><b>Token-Inflation Tax &amp; Model-Seconds/Solved</b> (matched <code>~281 tok/s</code> row, <code>−31%</code> tokens vs. <code>Distilled 1/1</code>, <code>−55.9%</code> model-s/solved vs. <code>4/4</code>)</sub>
    </td>
  </tr>
</table>

### 26.4B Sparse-MoE Single-Turn & Search/Tool Agents (`TML-d24-varloop`, vLLM)

Unified official uncapped `T=1.0, top_p=1.0, avg@4` single-turn benchmarks, full **BrowseComp-Plus avg@2** (`16,600` episodes, `Qwen3-32B-FP8` judge), and external **`Qwen3-235B` τ²-bench avg@4** (`13,344` episodes) under live **Policy I-exact** APC serving (paper Table 3; `3/1` row in Tables 23, 27, 28):

| Model (`TML-d24-varloop`) | *m*/*n* | GPQA | GW 256K | MRCR 512K | 3-Bench Avg [128K Dec.] | BrowseComp-Plus avg@2 | τ²-bench avg@4 |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Original | 4/4 | 82.6 | 65.2 | 95.5 | 81.1 [1.00×] | 49.4% (`1.00×`) | 74.7% (`1.00×`) |
| Original | 3/3 | **83.5** | 62.2 | **90.1** | **78.6** [1.27×] | 48.4% (`1.37×`) | 73.7% (`1.29×`) |
| **LoopBridge KV-Only (`r=0`, 0.025%)** | **4/3** | 82.6 | **62.4** | 84.6 | 76.5 [1.27×] | **48.7%** (`1.35×`) | **75.4%** (`1.30×`) |
| Original | 2/2 | 78.3 | 55.5 | 68.2 | 67.3 [1.72×] | 40.5% (`1.95×`) | 70.0% (`1.65×`) |
| **LoopBridge KV-Only (`r=0`, 0.017%)** | **4/2** | **80.7\*** | 57.2 | 70.6 | 69.5 [**1.73×**] | 43.9%\* (**`2.02×`**) | **73.0%** (`1.63×`) |
| **LoopBridge (+merged LoRA, 0.25%)** | **4/2** | 80.2 | **60.7\*** | **76.9\*** | **72.6\*** [**1.73×†**] | **44.0%\*** (`2.00×`) | 71.9% (**`1.68×`**) |
| Original | 1/1 | 69.6 | 20.2 | 21.5 | 37.1 [2.68×] | 27.0% (`2.49×`) | 50.4% (**`1.76×`**) |
| **LoopBridge (+merged LoRA, 0.23%)** | **4/1** | **72.7** | **50.0\*** | **36.8\*** | **53.2\*** [**2.72×†**] | **39.5%\*** (**`2.66×`**) | **60.6%\*** (`1.64×`) |

<sub><i>*95% task-clustered paired bootstrap CI excludes zero vs. equal-<i>n</i> Original (extending BrowseComp-Plus to all 4 evaluated seeds narrows <code>r=0 4/2</code> vs. <code>2/2</code> from <code>+3.3*</code> to non-significant <code>+1.45 pp, p=0.11</code>; paper Table 27). †<code>[128K Dec.]</code> is 128K <code>B=4</code> pure decode tok/s vs. <code>4/4</code> (proxy on <code>r=0 4/2</code> and <code>v3 4/1</code>; merged LoRA matches <code>r=0</code> within <code>≤1.2%</code> on decode-bound Table 29 workloads, <code>+4.4–4.7%</code> TPOT on short cold 8K/32K <code>B=1</code>; 128K/4/512 full-batch E2E is <code>1.05× / 1.13× / 1.22×†</code>, and concurrent <code>C=32</code> 3-task eval wall ratio is <code>1.22×</code> at <code>4/3</code>, <code>1.45× / 1.36×</code> at <code>4/2</code>, and <code>1.08×</code> at <code>4/1</code> vs. <code>1.21×</code> at <code>1/1</code> under <code>2.2–2.3×</code> <code>n=1</code> token inflation). The <code>4/2</code> and <code>4/1</code> mixtures include <code>41% / 32%</code> custom MRCR/BFS templates (removing them reduces the <code>top_p=0.95</code> 5-Bench <code>4/2</code> vs. learned <code>2/2</code> delta from <code>+2.65*</code> to <code>+0.70</code> n.s., paired interaction <code>+1.96 [-0.09, +4.03]</code>; Section 5.6). Pre-SWE 26.4B vLLM runs (BrowseComp-Plus, τ²-bench, and unbatched <code>≤512</code>-token GPQA/LCB prompts; <code>84/175</code> LCB prompts are <code>≤512</code> tokens under our released template, while historical pre-staged LCB lengths were unarchived) preceded our <code>PIECEWISE</code> prefill guard, while 16K-chunked GW 256K, MRCR 16K–512K, and LBv2 1M ran genuine <i>m</i>-pass prefill (Table 6 &amp; Sections 3.3, 5.3–5.6).</i></sub>

<p align="center">
  <img src="paper/figs/fig_multiturn_agentic.png" alt="Multi-turn agentic Pareto frontier on BrowseComp-Plus, tau2-bench, and 64K hardware serving" width="98%">
  <br/>
  <sub><b>Agentic (94–96% APC) &amp; 64K cold serving Pareto (0% APC, single GPU-A).</b> LoopBridge improves equal-<i>n</i> baselines on BrowseComp-Plus (<b>+12.4*</b> at <code>4/1</code>, <b>+3.3*</b> 2-seed / <code>+1.4</code> n.s. 4-seed at <code>4/2</code>) and τ²-bench (<code>r=0 4/3</code> hits <b>75.4%</b>, matching <code>4/4</code> at <b>1.30×</b>), cutting compute per solved task by up to <b>53%</b> and shifting 64K serving throughput by <b>1.72–2.69×</b>.</sub>
</p>

### Dense Looped Models (`Ouro-2.6B`, `Ouro-Thinking`, `Ouro-1.4B` & `Lev`)

| Method (`Ouro-2.6B`) | *m*/*n* | 11-Bench Avg | 3-Seed Mean | 800 CoT Acc | Throughput (B=1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original `1/1` / Distilled `1/1` (KD) | 1/1 | 44.2 / 49.5 | — / 49.6 | 27.8% / 34.2% | 28.3 (`4.2×`) / 26.6 (`3.9×`) tok/s |
| **LoopBridge** | **4/1** | **58.2** | **58.3 ± 0.1** | **45.0%** | **27.7 tok/s (`4.1×`)** |
| Original `2/2` / Distilled `2/2` (KD) | 2/2 | 63.7 / 66.2 | — / 66.1 | 57.1% / 59.2% | 13.6 / 13.6 tok/s (`2.0×`) |
| **LoopBridge** | **4/2** | **69.1** | **68.6 ± 0.4** | **62.5%** | **14.3 tok/s (`2.1×`)** |
| Original `4/4` (ceiling) | 4/4 | 71.9 | — | 69.1% | 6.7 tok/s (`1.0×`) |

- **Broad transfer & scope:** **Ouro-2.6B-Thinking `4/2`** matches `4/4` on batched GSM8K (`94.6%` vs. `94.3%`) at **2.0×** throughput (`247` vs. `122` tok/s at `B=16`) and beats `4/4` on all 4 real HELMET RAG tasks while trailing `4/4` on synthetic `recall_jsonkv` (`67.6%` vs. `100.0%`); **Ouro-1.4B `4/1`** rises `34.7 → 44.5`; **Inkling-2-Mini `3/2`** rescues fixed-depth single-turn collapse (`2.2% → 57.7%`, `+5.7*` vs. Distilled `2/2`, though multi-turn agent transfer failed: paper Table 27b); and **Lev** gains across all 13/13 `m > n` pairs overall (4-seed mean `+3.6` to `+6.2` at 1 decision loop), driven by in-distribution tiers (`tier=far` OOD 4-seed mean transfer is near zero or negative, `-1.7` to `-0.1` pp; Appendix M). Ouro's 48M open corpus was not decontaminated (overlap-free splits & contamination-amplification analysis in paper Appendix G; fixed-adapter `1/1 → 4/1` raises 11-bench avg `47.0 → 58.2`).

<details>
<summary><b>More Visual Highlights</b> (Per-Benchmark Breakdown, 512K Context Decay, Test-Time Scaling &amp; Cost/Solved)</summary>
<br/>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="paper/figs/fig_inkling_main.png" alt="26.4B per-benchmark breakdown" width="98%"><br/>
      <sub><b>26.4B Single-Turn Breakdown</b> (GPQA, GW 256K, MRCR 512K)</sub>
    </td>
    <td align="center" width="50%">
      <img src="paper/figs/fig_mrcr_decay.png" alt="MRCR 16K-512K capacity decay" width="98%"><br/>
      <sub><b>512K Capacity Decay</b> (<code>4/2</code> +LoRA extends ≥90% context 2× to 256K)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="paper/figs/fig_tts_pareto.png" alt="Parallel test-time scaling x LoopBridge" width="98%"><br/>
      <sub><b>Parallel Test-Time Scaling</b> (GPQA Maj@8 <b>83.8%</b>; BC+ Conf@4 <b>61.2%</b>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="paper/figs/fig_cost_per_solved.png" alt="Compute per solved task" width="98%"><br/>
      <sub><b>Compute per Solved Task</b> (up to <b>−53%</b> LLM-s/solved vs. <code>4/4</code>)</sub>
    </td>
  </tr>
</table>
<p><i>All 20 figures, 32 tables, and 62 pages are compiled in <a href="paper/loopbridge.pdf"><code>paper/loopbridge.pdf</code></a> and mapped 1-to-1 in <a href="REPRODUCE.md"><code>REPRODUCE.md</code></a>.</i></p>
</details>

---

## How It Works

<p align="center">
  <img src="paper/figs/fig0_method.png" alt="LoopBridge architecture diagram" width="88%">
</p>

1. **Foldable Prompt KV Bridge (`r=0`).** The frozen backbone runs *m* prefill loops; lightweight cross-loop KV projections map deep prompt caches into the *n*-loop decode space and **fold once after prefill** at zero decode compute ([`ouro/adapter_model.py`](ouro/adapter_model.py), [`inkling/model.py`](inkling/model.py)).
2. **Optional Merged Decode LoRA.** When decode depth is out of distribution (fixed-depth models or un-gated `n=1`) or long single-turn rollouts use uncapped sampling, decode-only LoRA is **statically merged** before serving (`≤1.2%` latency difference across decode-bound Table 29 workloads; `≤0.3%` on `B=1` 5-turn sessions).
3. **Policy I-exact (`inc_exact`) Multi-Turn APC & `PIECEWISE` / Twin-<i>G</i><sub>full</sub> Guards.** In vLLM ([`inkling/vllm_loopbridge.py`](inkling/vllm_loopbridge.py)), raw *m*-loop prompt blocks stay cached in Automatic Prefix Caching (`98–99%` on 80–130 turn SWE-bench coding trajectories with `PIECEWISE` / twin-<i>G</i><sub>full</sub> prefill guards restoring `0.0000` logprob parity; earlier BrowseComp-Plus and τ²-bench runs achieved `94–96%` APC prior to the `PIECEWISE` guard, see paper Table 6 & Section 5.4) while decode reads a parallel folded shadow view.

---

## Quick Start

```bash
# 1. Clone (full repo with per-item scores & logs; or sparse code-only clone ~8.5 MB below)
git clone https://github.com/yanghu819/loopbridge && cd loopbridge

# 2. Verify 2,656 assertions across Ouro/Lev/Inkling/LBv2-clean/SWE-bench/ACL per-item CSVs & provenance hashes on CPU (~30s -> 0 discrepancies)
uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro

# 3. Download the 24 live SHA256-verified checkpoints & 9 datasets (Hugging Face or ModelScope)
pip install -U huggingface_hub
hf download yanghu819/LoopBridge --local-dir ./checkpoints
hf download --repo-type dataset yanghu819/LoopBridge-Data --local-dir ./loopbridge-data
for f in ./loopbridge-data/*.tar.gz; do tar -xzf "$f" -C ./loopbridge-data; done

# 4. Serve a folded LoopBridge 4/2 adapter in vLLM with Policy I-exact multi-turn APC
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research \
    --mode loopbridge --m 4 --n 2 --pass-pairing anchored --multi-turn-policy inc_exact \
    --checkpoint ./checkpoints/tml-d24-varloop/loopbridge-4x2-kvonly-12m/checkpoint-12m.pt --max-model-len 262144
```

<details>
<summary><b>ModelScope mirror, lightweight clone (~8.5 MB) &amp; reproduction guides</b></summary>

```bash
# ModelScope mirror (Mainland China):
modelscope download --model torushy/LoopBridge --local_dir ./checkpoints
modelscope download --dataset torushy/LoopBridge-Data --local_dir ./loopbridge-data

# Code-only lightweight clone (~8.5 MB):
git clone --filter=blob:none --no-checkout https://github.com/yanghu819/loopbridge
cd loopbridge && git sparse-checkout set --no-cone '/*' '!ouro/results' '!inkling/results' && git checkout main
```

- **[`REPRODUCE.md`](REPRODUCE.md)** — Exact script-to-table/figure map, full list of the 24 live checkpoint paths, GPU training launchers, and vLLM evaluation commands.
- **[`docs/ARCHIVE.md`](docs/ARCHIVE.md)** — Cold-archive overview and download pointers (exact SHA256 hashes and manifests live in [`inkling/results/provenance.json`](inkling/results/provenance.json) and `SHA256SUMS.txt` on Hugging Face / ModelScope).

</details>

---

## Citation & License

```bibtex
@misc{hu2026loopbridge,
  title  = {{LoopBridge}: Deep Prefill, Shallow Decode for Efficient Looped Transformers},
  author = {Hu, Yang},
  year   = {2026},
  url    = {https://github.com/yanghu819/loopbridge}
}
```

Released under the [MIT License](LICENSE). Third-party attributions and upstream licenses are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
