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
[![ModelScope Mirror](https://img.shields.io/badge/ModelScope-Mirror-624AFF?style=flat)](https://modelscope.cn/models/torushy/LoopBridge)
[![Reproducibility](https://img.shields.io/badge/Reproducible-0--diff%20verified-0F766E?style=flat&logo=checkmarx&logoColor=white)](REPRODUCE.md)
[![License: MIT](https://img.shields.io/badge/Fully%20Open--Source-MIT-10B981?style=flat)](LICENSE)

[**Paper**](paper/loopbridge.pdf) · [**Checkpoints (HF**](https://huggingface.co/yanghu819/LoopBridge) / [**MS)**](https://modelscope.cn/models/torushy/LoopBridge) · [**Data (HF**](https://huggingface.co/datasets/yanghu819/LoopBridge-Data) / [**MS)**](https://modelscope.cn/datasets/torushy/LoopBridge-Data) · [**Results**](#core-results) · [**Method**](#how-it-works) · [**Quick Start**](#quick-start) · [**Reproduce**](REPRODUCE.md) · [**Citation**](#citation--license)

</div>

<br/>

Looped language models run the same loop count for prompt prefill and token decode—even though at batch 1 prefill takes **<3%** of chain-of-thought wall time and decode takes **>97%**. **LoopBridge** unties prefill depth (*m*) from decode depth (*n* < *m*) using a tiny adapter (**0.017–0.25%** of parameters on 26.4B sparse-MoE; **2.4%** on Ouro-2.6B) that folds into the prompt KV cache once after prefill, preserving **Original *n*/*n*'s native decode speed (<1% overhead)** in both PyTorch and vLLM.

> **Fully Open-Source in this Repo (MIT):** Every piece of LoopBridge is publicly released—full training & evaluation code ([`ouro/`](ouro/), [`inkling/`](inkling/)), live Day-0 vLLM **Policy I-exact** multi-turn serving with `PIECEWISE` / twin-<i>G</i><sub>full</sub> prefill guards ([`inkling/vllm_loopbridge.py`](inkling/vllm_loopbridge.py)), all raw per-item evaluation & timing logs, a one-command **0-diff** paper verifier (`1,892` assertions), plus **24 SHA256-verified checkpoints** and **9 datasets** live on [Hugging Face](https://huggingface.co/yanghu819/LoopBridge) and [ModelScope](https://modelscope.cn/models/torushy/LoopBridge) *(with the 2 new SWE-bench Stage-2 checkpoints and Stage-2 on-policy mix queued for upload and reproducible via [`REPRODUCE.md`](REPRODUCE.md))*.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/teaser_horizontal_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/teaser_horizontal.png">
    <img src="docs/assets/teaser_horizontal.png" alt="LoopBridge shifts the accuracy-speed Pareto frontier across SWE-bench Verified, multi-turn search/tool agents, 26.4B single-turn, and 2.6B dense Ouro" width="98%">
  </picture>
  <br/>
  <sub><b>Asymmetric looping (<i>m</i>/<i>n</i>, <i>m</i> &gt; <i>n</i>) raises accuracy at native <i>n</i>-loop speed across coding agents, search/tool agents, single-turn tasks, and dense models</b> (single GPU; up &amp; right = better). (a) <b>26.4B SWE-bench Verified</b> (Full 500, 3-seed): symmetric <code>1/1</code> bends backward from the token-inflation tax, whereas <code>LB 4/1</code> hits <b>73.7 ± 0.4%</b> (<b>1.80×</b> vs. <code>3/3</code>, <b>2.33×</b> vs. <code>4/4</code>), beating equal-budget <code>Distilled 1/1</code> by <b>+8.3*</b> (<b>1.47×</b>). (b) <b>26.4B Search &amp; Tool Agents</b> (29,944 eps): <code>r=0 4/3</code> matches <code>4/4</code> at <b>1.32×</b>, <code>4/2</code> <b>+3.2</b> at <b>1.82×</b>, <code>4/1</code> <b>+11.3</b> at <b>2.09×</b>. (c) <b>26.4B Single-Turn</b> (512K): <code>4/2</code> <b>+5.3*</b> at <b>1.73×</b>, <code>4/1</code> <b>+16.1*</b> at <b>2.72×</b>. (d) <b>2.6B Ouro</b> (11-Bench): <code>4/2</code> <b>+5.4</b> at <b>2.12×</b>, <code>4/1</code> <b>+14.0</b> at <b>4.11×</b>.</sub>
</p>

---

## Core Results

### Autonomous Software Engineering: SWE-bench Verified (Full 500 & Disjoint Blind-450)

Evaluated on all **500 SWE-bench Verified** issues (`TML-d24-varloop-research`, official `bash-only` `max_steps=250`, `262K` context, `T=1.0, top_p=1.0, reasoning_effort="high"`, bit-exact append-only token IDs sustaining **98.2%–98.9% APC**, untouched offline `swebench==4.1.0` grader). Symmetric `Original 1/1` decodes `2.53×` faster per token than `4/4` yet suffers a severe **Token-Inflation Tax** (130.0 steps / 52.7K tokens → `187.7 s`, *slower* than `2/2` at `152.4 s`). **Only two points survive on the 7-arm empirical Pareto frontier: `LB 4/1 (Agent-v10)` and `Original 3/3`.**

| Arm (`m/n`) | Full 500 | Blind-450 | Δ vs. Dist. 1/1 (McNemar `p`) | Mean LLM s (vs. 3/3) | Cost/Solved (Δ vs. 4/4) | ≥128K (`N=60`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original `4/4` | 75.80% | 76.22% | +10.40\* (`2.08e-8`) | 256.9 s (`0.77×`) | 338.9 s (+0.0%) | 61.67% |
| **Original `3/3` (Native Frontier)** | **76.20%** | **76.00%** | +10.80\* (`6.42e-10`) | **197.9 s (`1.00×`)** | **259.8 s (−23.4%)** | 55.00% |
| Original `2/2` | 72.00% | 72.22% | +6.60\* (`8.10e-4`) | 152.4 s (`1.30×`) | 211.6 s (−37.6%) | 51.67% |
| Original `1/1` | 58.80% | 58.00% | −6.60\* (`6.10e-4`) | 187.7 s (`1.05×`) | 319.2 s (−5.8%) | 35.00% |
| Distilled `1/1` *(35M tok equal-budget, +28% params)* | 65.40% | 66.00% | — | 161.5 s (`1.23×`) | 247.0 s (−27.1%) | **35.00% (+0.0 pp)** |
| LB `4/1` *(Stage-1, 24M tok, 0 SWE data)* | 71.60% | 71.56% | **+6.20\* (`6.39e-4`)** | 132.5 s (`1.49×`) | 185.1 s (−45.4%) | 53.33% |
| **LB `4/1` (Stage-2, 3-Seed Mean ± SD)** | **73.67 ± 0.42%** | **73.19 ± 0.46%** | **+8.27\* (all `p ≤ 1.09e-5`)** | **110.0 ± 2.5 s (`1.80×`)** | **149.4 ± 4.0 s (−55.9%)** | **52.78 ± 5.09%** |

<sub><i>All 16 single-seed comparisons vs. <code>Distilled 1/1</code> across Full 500 and Blind-450 survive Holm–Bonferroni correction (<code>p_adj ≤ 4.65e-3 &lt; 0.01</code>), isolating the joint causal effect of 4-pass prefill + Global-3 KV folding over 1-pass prefill + pre-loop LoRA. Relative to <code>Original 3/3</code>, 3-seed <code>LB 4/1</code> retains <b>96.7%</b> of peak native accuracy (<code>−2.53 pp</code>) at <b>1.80×</b> speed (<b>2.33×</b> vs. <code>4/4</code>) and <b>−42.5%</b> lower Cost/Solved (<b>−55.9%</b> vs. <code>4/4</code>), empirically dominating <code>Original 2/2</code> in 2D space across all three seeds (non-inferior/higher accuracy, 3-seed <code>+1.67 pp [−0.54, +4.00]</code>, <code>Seed-42 p=0.154</code>, paired with <code>1.38×</code> speedup and <code>−29.4%</code> Cost/Solved). Exogenous long-context bucket <code>≥128K</code> uses binary <code>128K = 131,072</code> tokens (<code>N=60</code>). On the exact 239 bugs solved by all 7 Seed-42 arms (<code>Common-239</code>), <code>LB 4/1</code> cuts output from <code>37.4K</code> (<code>Orig 1/1</code>) / <code>28.7K</code> (<code>Distilled 1/1</code>) to <b>20.5K tokens (70.2 s)</b>, matching <code>Orig 4/4</code> (<code>19.6K</code>) at <code>2.56×</code> throughput. See <a href="docs/blog_swebench_v2.md">full blog write-up</a> and Section 5.2 / Appendix P of <a href="paper/loopbridge.pdf"><code>paper/loopbridge.pdf</code></a>.</i></sub>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="paper/figs/fig_swe_pareto_causal.png" alt="SWE-bench Verified Pareto frontier and exogenous context scaling" width="99%"><br/>
      <sub><b>Full 500 Pareto Frontier &amp; Exogenous Context Scaling</b> (<code>Distilled 1/1</code> gains <code>+0.0 pp</code> at <code>≥128K</code>; <code>LB 4/1</code> gains <code>+17.8 pp</code>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="paper/figs/fig_swe_mechanism_decomp.png" alt="SWE-bench Verified Token-Inflation Tax and Cost per Solved Issue" width="99%"><br/>
      <sub><b>Token-Inflation Tax &amp; Cost/Solved</b> (same <code>~281 tok/s</code> row, <code>−31%</code> tokens vs. <code>Distilled 1/1</code>, <code>−55.9%</code> GPU-s/solved vs. <code>4/4</code>)</sub>
    </td>
  </tr>
</table>

### 26.4B Sparse-MoE Single-Turn & Search/Tool Agents (`TML-d24-varloop`, Day-0 vLLM)

Unified official uncapped `T=1.0, top_p=1.0, avg@4` single-turn benchmarks, full **BrowseComp-Plus avg@2** (`16,600` episodes, `Qwen3-32B-FP8` judge), and external **`Qwen3-235B` τ²-bench avg@4** (`13,344` episodes) under live **Policy I-exact** APC serving:

| Model (`TML-d24-varloop`) | *m*/*n* | GPQA | GW 256K | MRCR 512K | 3-Bench Avg [128K Dec.] | BrowseComp-Plus avg@2 | τ²-bench avg@4 |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| Original (native) | 4/4 | 82.6 | 65.2 | 95.5 | 81.1 [1.00×] | 49.4% (`1.00×`) | 74.7% (`1.00×`) |
| Original (native) | 3/3 | **83.5** | 62.2 | **90.1** | **78.6** [1.27×] | 48.4% (`1.37×`) | 73.7% (`1.29×`) |
| **LoopBridge KV-Only (`r=0`, 0.025%)** | **4/3** | 82.6 | **62.4** | 84.6 | 76.5 [1.27×] | **48.7%** (`1.35×`) | **75.4%** (`1.30×`) |
| Original (native) | 2/2 | 78.3 | 55.5 | 68.2 | 67.3 [1.72×] | 40.5% (`1.95×`) | 70.0% (`1.65×`) |
| **LoopBridge KV-Only (`r=0`, 0.017%)** | **4/2** | **80.7\*** | 57.2 | 70.6 | 69.5 [**1.73×**] | 43.9%\* (**`2.02×`**) | **73.0%** (`1.63×`) |
| **LoopBridge (+merged LoRA, 0.25%)** | **4/2** | 80.2 | **60.7\*** | **76.9\*** | **72.6\*** [**1.73×**] | **44.0%\*** (`2.00×`) | 71.9% (**`1.68×`**) |
| Original (native) | 1/1 | 69.6 | 20.2 | 21.5 | 37.1 [2.68×] | 27.1% (`2.49×`) | 50.5% (**`1.76×`**) |
| **LoopBridge (+merged LoRA, 0.23%)** | **4/1** | **72.7** | **50.0\*** | **36.8\*** | **53.2\*** [**2.72×**] | **39.5%\*** (**`2.66×`**) | **60.6%\*** (`1.64×`) |
| **LoopBridge (+merged LoRA, 0.13%)** | **3/1** | 71.1 | 42.8\* | 33.4\* | 49.1\* [2.71×] | 38.7%\* (`2.58×`) | 60.4%\* (`1.68×`) |

<sub><i>*95% task-clustered paired bootstrap CI excludes zero vs. equal-<i>n</i> Original. On multi-turn agents at <code>n ≥ 2</code>, the tiny frozen-decoder <code>r=0</code> KV bridge (4.5–6.6M params, zero base-weight edits) suffices; on <code>n ≤ 2</code> single-turn long-context and fixed-depth models, statically merged LoRA boosts accuracy with &lt;0.3% latency overhead.</i></sub>

<p align="center">
  <img src="paper/figs/fig_multiturn_agentic.png" alt="Multi-turn agentic Pareto frontier on BrowseComp-Plus, tau2-bench, and 64K hardware serving" width="98%">
  <br/>
  <sub><b>Agentic &amp; 64K live vLLM serving Pareto (single GPU, 94–96% APC).</b> LoopBridge dominates equal-<i>n</i> baselines on BrowseComp-Plus (<b>+12.4*</b> at <code>4/1</code>, <b>+3.3*</b> at <code>4/2</code>) and τ²-bench (<code>r=0 4/3</code> hits <b>75.4%</b>, matching <code>4/4</code> at <b>1.30×</b>), while cutting compute per solved task by up to <b>53%</b> and shifting 64K serving throughput by <b>1.72–2.69×</b>.</sub>
</p>

### Dense Looped Models (`Ouro-2.6B`, `Ouro-Thinking`, `Ouro-1.4B` & `Lev`)

| Method (`Ouro-2.6B`) | *m*/*n* | 11-Bench Avg | 3-Seed Mean | 800 CoT Acc | Throughput (B=1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original `1/1` / Distilled `1/1` (KD) | 1/1 | 44.2 / 49.5 | — / 49.6 | 27.8% / 34.2% | 28.3 (`4.2×`) / 26.6 (`3.9×`) tok/s |
| **LoopBridge (ours)** | **4/1** | **58.2** | **58.3 ± 0.1** | **45.0%** | **27.7 tok/s (`4.1×`)** |
| Original `2/2` / Distilled `2/2` (KD) | 2/2 | 63.7 / 66.2 | — / 66.1 | 57.1% / 59.2% | 13.6 / 13.6 tok/s (`2.0×`) |
| **LoopBridge (ours)** | **4/2** | **69.1** | **68.6 ± 0.4** | **62.5%** | **14.3 tok/s (`2.1×`)** |
| Original `4/4` (ceiling) | 4/4 | 71.9 | — | 69.1% | 6.7 tok/s (`1.0×`) |

- **Broad transfer:** **Ouro-2.6B-Thinking `4/2`** matches `4/4` on batched GSM8K (`94.6%` vs. `94.3%`) at **2.0×** throughput (`247` vs. `122` tok/s at `B=16`); **Ouro-1.4B `4/1`** jumps `34.7 → 44.5`; **Inkling-2-Mini `3/2`** rescues fixed-depth collapse (`2.2% → 57.7%`, `+5.7*` vs. Distilled `2/2`); and **Lev** gains across all 13/13 `m > n` pairs (`+0.5` to `+7.5`, peaking at `+4.4` to `+7.5*` at 1 decision loop).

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
      <sub><b>512K Capacity Decay</b> (<code>4/2</code> extends ≥90% context 2× to 256K)</sub>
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
<p><i>All 19 figures, 29 tables, and 31 controlled appendix arms are documented in <a href="paper/loopbridge.pdf"><code>paper/loopbridge.pdf</code></a> and mapped 1-to-1 in <a href="REPRODUCE.md"><code>REPRODUCE.md</code></a>.</i></p>
</details>

---

## How It Works

<p align="center">
  <img src="paper/figs/fig0_method.png" alt="LoopBridge architecture diagram" width="88%">
</p>

1. **Foldable Prompt KV Bridge (`r=0`).** The frozen backbone runs *m* prefill loops; lightweight cross-loop KV projections map deep prompt caches into the *n*-loop decode space and **fold once after prefill**—zero decode compute overhead ([`ouro/adapter_model.py`](ouro/adapter_model.py), [`inkling/model.py`](inkling/model.py)).
2. **Optional Merged Decode LoRA.** When decode weights also need adaptation (`n ≤ 2` single-turn or fixed-depth backbones), decode-only LoRA is **statically merged** before serving (`<0.3%` latency delta).
3. **Policy I-exact Multi-Turn APC & `PIECEWISE` / Twin-<i>G</i><sub>full</sub> Guards.** In Day-0 vLLM ([`inkling/vllm_loopbridge.py`](inkling/vllm_loopbridge.py)), raw *m*-loop prompt blocks stay cleanly cached in Automatic Prefix Caching (`94–99%` live hit rate across 80–130 turn coding trajectories) while decode reads a parallel folded shadow view, and vLLM V1's `PIECEWISE` (`≤512`-token) and 1-token APC prefill CUDA graphs are pinned to frozen *m*-pass prefill (`0.0000` logprob parity).

---

## Quick Start

```bash
# 1. Clone (full repo with per-item scores & logs; or sparse code-only clone < 6 MB below)
git clone https://github.com/yanghu819/loopbridge && cd loopbridge

# 2. Verify EVERY paper number & provenance hash on a CPU (~30s -> 0 discrepancies)
uv run --with numpy --with math-verify python inkling/verify_paper_numbers.py --with-ouro

# 3. Download all 24 live SHA256-verified checkpoints & 9 datasets (Hugging Face;
#    2 SWE Stage-2 checkpoints + Stage-2 on-policy mix are queued for upload & reproducible via REPRODUCE.md)
pip install -U huggingface_hub
hf download yanghu819/LoopBridge --local-dir ./checkpoints
hf download --repo-type dataset yanghu819/LoopBridge-Data --local-dir ./loopbridge-data
for f in ./loopbridge-data/*.tar.gz; do tar -xzf "$f" -C ./loopbridge-data; done

# ModelScope mirror (Mainland China):
#   modelscope download --model torushy/LoopBridge --local_dir ./checkpoints
#   modelscope download --dataset torushy/LoopBridge-Data --local_dir ./loopbridge-data
```

<details>
<summary><b>Code-only lightweight clone (&lt; 6 MB)</b> &amp; reproduction pointers</summary>

```bash
git clone --filter=blob:none --no-checkout https://github.com/yanghu819/loopbridge
cd loopbridge && git sparse-checkout set --no-cone '/*' '!ouro/results' '!inkling/results' && git checkout main
```

- **[`REPRODUCE.md`](REPRODUCE.md)** — Exact script-to-table/figure map, GPU training launchers, and Day-0 vLLM evaluation commands.
- **[`docs/ARCHIVE.md`](docs/ARCHIVE.md)** — Full manifest of all 24 live checkpoints, 9 datasets (plus queued SWE Stage-2 artifacts), and SHA256 provenance records.

</details>

---

## Citation & License

```bibtex
@misc{hu2026loopbridge,
  title  = {{LoopBridge}: Should Prefill and Decode Loop Equally?},
  author = {Hu, Yang},
  year   = {2026},
  url    = {https://github.com/yanghu819/loopbridge}
}
```

Released under the [MIT License](LICENSE). Third-party components under `third_party/ouro/`, `ouro/licenses/`, and `inkling/licenses/` retain their upstream licenses.
