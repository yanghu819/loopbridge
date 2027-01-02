# Why Faster 1-Pass Agents Can Be Slower: Breaking the Token-Inflation Tax on SWE-bench Verified with LoopBridge

*Extending LoopBridge from BrowseComp-Plus and τ²-bench to multi-turn software engineering (500 issues, 80–130 turns, 262K context), with an equal-budget token-matched control, a vLLM `PIECEWISE` CUDA Graph bug fix, and negative results.*

---

## Why Naive 1-Pass Compression Backfires on Coding Agents

In LoopBridge, prompt prefill runs in parallel and averages under 3% of batch-1 Ouro-2.6B reasoning latency (4.7% on GSM8K alone), while sequential decode takes over 97%. Decoupling prefill depth (`m`) from decode depth (`n < m`) via a one-shot foldable prompt KV bridge shifts the accuracy–speed frontier across Ouro-2.6B, 512K single-turn retrieval, BrowseComp-Plus, and τ²-bench.

Autonomous software engineering on **SWE-bench Verified** (`N=500`) is a harder test:
- Trajectories average **80–130 interactive bash turns**.
- Context windows routinely exceed 100K tokens (60 of 500 tasks exceed binary `128K = 131,072` tokens).
- With append-only integer token IDs on the client and Dual-View Shadow APC (`Policy I-exact`) on the server, Automatic Prefix Caching (APC) hits **98.2%–98.9%**, so wall time is overwhelmingly decode-bound.

Under these conditions, reducing symmetric depth to `Original 1/1` incurs a **token-inflation tax**:
- `Original 1/1` decodes **2.53× faster per token** than `Original 4/4` (`280.6` vs. `110.9 tok/s`).
- Because its 1-pass context representation loses track of edits and repository state, it runs for **130.0 steps and 52.7K generated tokens** — finishing in **187.7 s per task** (slower than `Original 2/2` at 152.4 s) while dropping to **58.8% resolved** (`319.2 s` per solved issue).

---

## Main Results: Two Points on the Full-500 Pareto Frontier

Evaluated on all 500 SWE-bench Verified issues on single GPU-B servers using `TML-d24-varloop-research` under our custom minimal bash-only harness (`inkling/swebench/eval_swebench_minimal.py`, `max_steps=250`, `262K` context, `T=1.0, top_p=1.0, reasoning_effort="high"`; 4,500 per-item rows, `dev50_ids.json`, `holm16_mcnemar.csv`, and verbatim grader logs in `inkling/results/swebench/`) with **offline `swebench==4.1.0` grading components** (marker-bounded log parsing, which introduces a uniform `≤2.0 pp` upper-bound shift across all arms from 9 live-internet unit tests plus 1 parser false negative `astropy-7606`, 8/4,500 `UNPARSED` marker blocks, and ~1.0–2.5 pp of test-file collisions, harness differences, and seed variance; Appendix P.3):

| Method (`m/n`) | Full 500 | Non-Dev-450 | Δ vs. Distilled 1/1 (McNemar `p`) | Mean LLM s (vs. 3/3) | Time/Solved (Δ vs. 4/4) | ≥128K (`N=60`) |
|---|---:|---:|---:|---:|---:|---:|
| Original 4/4 | 75.80% | **76.22%** | +10.40\* (`2.08e-8`) | 256.9 s (`0.77×`) | 338.9 s (+0.0%) | **61.67%** |
| Original 3/3 | **76.20%** | 76.00% | +10.80\* (`6.42e-10`) | 197.9 s (`1.00×`) | 259.8 s (−23.4%) | 55.00% |
| Original 2/2 | 72.00% | 72.22% | +6.60\* (`8.10e-4`) | 152.4 s (`1.30×`) | 211.6 s (−37.6%) | 51.67% |
| Original 1/1 | 58.80% | 58.00% | −6.60\* (`6.10e-4`) | 187.7 s (`1.05×`) | 319.2 s (−5.8%) | 35.00% |
| Distilled 1/1 *(35M-token equal-budget, +28% params)* | 65.40% | 66.00% | — | 161.5 s (`1.23×`) | 247.0 s (−27.1%) | 35.00% (+0.0 pp) |
| LB 4/1 *(Stage-1, 24.02M JSD tok, no SWE-bench; 31.5% OpenCodeReasoning, 31.7% templates, ~4.6% APIGen, ~2.5% SWE-smith)* | 71.60% | 71.56% | +6.20\* (`6.39e-4`) | 132.5 s (`1.49×`) | 185.1 s (−45.4%) | 53.33% |
| LB 4/1 *(Stage-2, 3-Eval-Seed Mean ± SD)* | 73.67 ± 0.42% | 73.19 ± 0.46% | +8.27\* (all `p ≤ 1.09e-5`) | **110.0 ± 2.5 s (`1.80×`)** | **149.4 ± 4.0 s (−55.9%)** | 52.78 ± 5.09% |

<p align="center">
  <img src="../paper/figs/fig_swe_pareto_causal.png" alt="SWE-bench Verified Full 500 Pareto Frontier and Exogenous Context Scaling" width="96%">
</p>

On Full 500, only `LB 4/1 (Stage-2)` and `Original 3/3` sit on the empirical Pareto frontier (on Blind-450, `Original 4/4` edges `3/3` by one issue at `76.22%` vs. `76.00%`, forming a 3-point frontier):
- Relative to `Original 3/3`, 3-seed `LB 4/1 (Stage-2)` retains **96.7%** of peak accuracy (`−2.53 pp [−4.73, −0.33]`) while running **1.80× faster** (`[1.71, 1.89]`; **2.33×** vs. `4/4`) and reducing GPU-seconds per solved issue by **42.5%** (**55.9%** vs. `4/4`).
- Across three evaluation seeds of one Stage-2 checkpoint (`74.0% / 73.8% / 73.2%`), `LB 4/1 (Stage-2)` matches `Original 2/2` accuracy (3-seed pooled `+1.67 pp [−0.54, +4.00]`, seed-42 `+2.00 pp`, `p = 0.154`) at **1.38×** higher speed and **29.4%** lower Cost/Solved.
- Chronologically, an earlier 60-step, 180K-context baseline pilot on all 500 issues informed the common 250-step limit, after which configuration selection used a stratified 50-task dev split (`Dev-50`); every headline comparison replicates on the 450 issues outside `Dev-50` (**Non-Dev-450**, archived as `Blind-450`, `N=450`; excluding 142 pure-Python issues touched in an earlier pre-Stage-2 prototype yields `+7.47 pp` [`+4.22, +10.93`] over `Distilled 1/1` on `N=308`, `historical_pilot155_ids.json`).

---

## Equal-Budget Token-Matched Control: Deep Prefill + KV Folding vs. 1/1 Distillation

Could standard tied-loop 1/1 distillation on the exact same 35M KL tokens achieve the same gain? We tested **Distilled 1/1 (35M-token)** directly:
- **Identical token stream:** `24,018,228 + 11,016,830 = 35,035,058` supervised KL tokens (`~0.98` epochs on Stage-2: `13,536/13,822` sequences at global batch 32; matching teacher CE across logged Stage-2 steps, `max|Δ| = 0.00000000`), trained with Generalized JSD `β=0.30` (final logged Forward-KL `0.0309` for LoopBridge vs. `0.0423` for `Distilled 1/1`) using the same optimizer and cosine LR schedule without a separate LR sweep (`137.3` vs. `26.5` total GPU-h due to full-prefix gradient checkpointing).
- **More trainable capacity:** `+28.17%` more trainable parameters than LoopBridge (`78.23M` vs. `61.04M`, adding pre-loop layers 0–5 LoRA alongside decode LoRA).
- **Matched serving throughput:** `280.3 tok/s` vs. `283.7 tok/s`.

<p align="center">
  <img src="../paper/figs/fig_swe_mechanism_decomp.png" alt="SWE-bench Verified Full-500 Token-Inflation Tax and Cost per Solved Issue" width="96%">
</p>

This compares complete systems on the identical supervised token stream (changing `4-pass prefill + Global-3 KV folding` vs. `1-pass prefill + pre-loop LoRA` together; a separate coding-adapted `4/1` identity-map LoRA-only control was not trained):
1. `Distilled 1/1 (35M-token)` stalls at **65.40% @ 161.5 s**, trailing `LB 4/1 (Stage-2)` by **−8.27 pp across 3 seeds** (`s42`: `−8.60 pp`, exact two-sided McNemar `p = 1.27e-6`; all 16 comparisons vs. `Distilled 1/1` across Full 500 and Blind-450 [paper Table 30, Appendix P.1] survive Holm–Bonferroni correction at `max p_adj = 4.65e-3 < 0.01`) and **1.47× slower latency**.
2. Even **`LB 4/1 (Stage-1)`** (24.02M general/reasoning/coding JSD tokens [31.5% OpenCodeReasoning, 31.7% templates, `~4.6%` APIGen, `~2.5%` SWE-smith]; zero SWE-bench Verified data) beats 35M-token `Distilled 1/1` by **+6.20 pp (`p = 6.39e-4`)** and **1.22× faster latency**.
3. **Long-context cliff (`≥128K`, `N=60`, grouped by reference `Orig 4/4` prompt length):** On tasks exceeding binary `128K` (`131,072` tokens), 35M tokens of tied-loop distillation give `Distilled 1/1` **+0.00 pp** over bare `Original 1/1` (`35.0%` vs. `35.0%`), whereas `LB 4/1 (Stage-2)` reaches **52.8% ± 5.1% (+17.8 pp)**, statistically matching `Orig 2/2` (`51.7%`) and `Orig 3/3` (`55.0%`) within sampling variance.
4. **Descriptive `Common-239` subset:** Restricting to the 239 issues solved by all 7 seed-42 arms (47.8% of Full 500; post-treatment intersection, reported alongside Full 500 above), `Orig 1/1` generates `37.4K` tokens (`127.7 s`) and `Distilled 1/1` generates `28.7K` tokens (`97.0 s`, slower than `Orig 2/2`'s `96.0 s`), whereas `LB 4/1 (Stage-2)` solves the same bugs in **20.5K tokens (`70.2 s`)**, matching `Orig 4/4`'s `19.6K` tokens at 2.56× higher throughput.

---

## Engineering Lessons

1. **The vLLM V1 `PIECEWISE` CUDA Graph Prefill Bug (Affected 39.4% of Multi-Turn Steps):** When vLLM V1 captures its 51 `PIECEWISE` CUDA graphs for short prefills (`≤512` tokens), it constructs dummy batches with `num_reqs == num_tokens` (`1 tok/req`). Naive decode-batch detection misclassifies those graphs as pure decode — silently running 1-pass LoopBridge+LoRA instead of 4-pass frozen prefill on short non-cached multi-turn tool outputs (`18,897 / 47,909` = **39.4%** of SWE-bench turns). Pinning `PIECEWISE` capture/replay and `1`-token APC suffixes (via a shared-pool twin `G_full` graph) to frozen 4-pass prefill restored `0.0000` logprob parity at full decode speed (`283.7` vs. `110.9 tok/s` = `2.56×`).
2. **Offline External Suffix Mismatch vs. Frozen 4-Pass Teacher Continuations (Dev-50 exploratory selection, +10.0 pp):** Distilling on offline external trajectories from MIT-licensed `zgcagi/ZGCM-1.5-Data` (`deepswe_train`, `swe_atlas_qna_train`, `nl2repo_train`, generated by Qwen3.8-Max/Flash and DeepSeek teachers; `Off-Policy v9`, 20M KL tokens, plus initial `"arguments"` vs. `"args"` JSON key mismatch) degraded `Dev-50` by **−4.0 pp** below Stage-1 (`74.0% → 70.0%`, `teacher_ce = 0.53–0.66`). Keeping strictly 4-layer decontaminated prefixes from the same three `ZGCM-1.5-Data` subsets (`0/500` issues, `0/500` commits, `0` target-repo mentions in `general_v8`, verified via `inkling/swebench/{build_agentic_data,generate_onpolicy_suffixes}.py`) and regenerating **frozen 4-pass teacher continuations** (`Stage-2`, `11.0M` KL tokens, `3.4 GPU-h`) raised `Dev-50` by **+10.0 pp** to `80.0%` (note: on `N=50`, `35/50 → 40/50` has minimum two-sided exact paired `p ≥ 0.0625` and differs in token budget, so Dev-50 is exploratory selection rather than causal proof).

---

## Negative Results

1. **General-purpose `LB 4/2` bridges on SWE-bench `Dev-50`:** On directional `N=50` screening (where single-seed `T=1.0` variance spans `±10–14 pp`), coupled `r=0 4/2` ran at `208.2 s` while decoupled 32M-trained `4/2` (without SWE adaptation) hit decoupled `Orig 2/2`'s latency floor (`158.3` vs. `156.0 s`), motivating focusing Full-500 evaluation on `4/1`.
2. **Length-threshold switching (`L_th=64K`, `4/1 → 4/4`):** Evaluated on a prototype server branch and failed via bandwidth inversion (`39.4%` of generated tokens fall `≥64K` at `9.84 ms/tok`, raising mean latency by `50.1%` vs. static `4/1` and finishing slower than decoupled `Orig 2/2` at `156.0 s`).
3. **Zero-oracle text-only Test-Time Scaling (`Best-of-2/3`):** Despite high oracle coverage (`pass@2 = 78.3%`, `pass@3 = 80.8%`), exploratory static text-only diff judging stalled at `74.8% / 75.0%` (`0.8%` pairwise diff match; `42.9%` [6/14] and `45.5%` [5/11] on parsed disagreements — too small to distinguish from chance, offering no evidence of useful diff selection; dominated by `Orig 3/3` in serial time `224.4 / 337.2 s`, while parallel wall time `138.1 / 153.4 s` trades 2–3× parallel GPU cost for lower accuracy than `3/3`). Closing the `73.7% → 80.8%` gap motivates execution-guided sandbox verification, or lossless **self-speculative LoopBridge** (where preliminary pure 1-pass acceptance probes measure `92.0%–95.3%`, stabilizing at `92%–93%` out to `139K`).

---

*Full tables, 4,500 per-item CSV rows, `dev50_ids.json`, `holm16_mcnemar.csv`, verbatim `swebench==4.1.0` grader/error logs, and sanitized runner/data/training/serving scripts are in [`paper/loopbridge.pdf`](../paper/loopbridge.pdf) (Section 5.2 & Appendix P), [`inkling/results/swebench/`](../inkling/results/swebench/), [`inkling/swebench/`](../inkling/swebench/), and [`REPRODUCE.md`](../REPRODUCE.md). Queued for cluster upload: the 2 Stage-2 checkpoints (`lb_4_1_agent_v10`, `distilled_1_1_35m`), raw `mix_agentic_v10_onpolicy.jsonl`, and 9-arm patch tarball.*
