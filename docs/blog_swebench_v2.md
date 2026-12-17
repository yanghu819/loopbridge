# Why Faster 1-Pass Agents Can Be Slower: Breaking the Token-Inflation Tax on SWE-bench Verified with LoopBridge

*Extending LoopBridge from BrowseComp-Plus and τ²-bench to autonomous multi-turn software engineering (500 issues, 80–130 turns, 262K context) — plus an equal-budget causal proof, a subtle vLLM `PIECEWISE` CUDA Graph bug, and honest negative results.*

---

## The Counterintuitive Twist in Autonomous Coding Agents

In our [original LoopBridge release](https://github.com/yanghu819/loopbridge), we asked a simple question about looped Transformers: *if prompt prefill runs in parallel and takes <3% of batch-1 reasoning latency while sequential decode takes >97%, should prefill and decode really loop equally?* Decoupling prefill depth (`m`) from decode depth (`n < m`) via a one-shot foldable prompt KV bridge gave strong Pareto gains across Ouro-2.6B, 512K single-turn retrieval, BrowseComp-Plus, and τ²-bench.

Autonomous software engineering on **SWE-bench Verified** (`N=500`) is a much harsher stress test:
- Trajectories average **80–130 interactive bash turns**.
- Context windows routinely pass 100K tokens (60 of 500 tasks exceed `128 KiB = 131,072` tokens).
- With bit-exact append-only token IDs (`Policy I-exact`), Automatic Prefix Caching (APC) hits **98.2%–98.9%**, so GPU wall time is overwhelmingly decode-bound.

Under these conditions, naively shrinking symmetric depth to `Original 1/1` triggers a brutal **Token-Inflation Tax**:
- `Original 1/1` decodes **2.53× faster per token** than `Original 4/4` (`280.6` vs. `110.9 tok/s`).
- Yet because its shallow 1-pass context representation gets lost across large codebases, it thrashes for **130.0 steps and 52.7K generated tokens** — finishing in **187.7 s per task** (actually **slower** than `Original 2/2` at 152.4 s!) while collapsing to **58.8% resolved** (`319.2 s` per solved issue).

---

## Headline Result: Only Two Points Survive on the 7-Arm Pareto Frontier

Evaluated on all 500 SWE-bench Verified issues on single GPUs under the official `TML-d24-varloop-research` (`max_steps=250`, `262K` ctx, `T=1.0, top_p=1.0, reasoning_effort="high"`) protocol with an **unmodified offline `swebench==4.1.0` grader** (which introduces a uniform ~2.0 pp shift across all arms from 9 live-internet unit tests plus 1 parser false negative `astropy-7606`, leaving cross-arm deltas clean):

| Arm (`m/n`) | Full 500 | Blind-450 | Δ vs. Distilled 1/1 (McNemar `p`) | Mean LLM s (vs. 3/3) | Cost/Solved (Δ vs. 4/4) | ≥128K (`N=60`) |
|---|---:|---:|---:|---:|---:|---:|
| Original 4/4 | 75.80% | 76.22% | +10.40\* (`2.08e-8`) | 256.9 s (`0.77×`) | 338.9 s (+0.0%) | 61.67% |
| **Original 3/3 (Native Frontier)** | **76.20%** | **76.00%** | +10.80\* (`6.42e-10`) | **197.9 s (`1.00×`)** | **259.8 s (−23.4%)** | 55.00% |
| Original 2/2 | 72.00% | 72.22% | +6.60\* (`8.10e-4`) | 152.4 s (`1.30×`) | 211.6 s (−37.6%) | 51.67% |
| Original 1/1 | 58.80% | 58.00% | −6.60\* (`6.10e-4`) | 187.7 s (`1.05×`) | 319.2 s (−5.8%) | 35.00% |
| Distilled 1/1 *(35M equal-budget, +28% params)* | 65.40% | 66.00% | — | 161.5 s (`1.23×`) | 247.0 s (−27.1%) | **35.00% (+0.0 pp)** |
| LB 4/1 *(+LoRA v8, 24M, 0 SWE data)* | 71.60% | 71.56% | **+6.20\* (`6.39e-4`)** | 132.5 s (`1.49×`) | 185.1 s (−45.4%) | 53.33% |
| **LB 4/1 (Agent-v10, 3-Seed Mean ± SD)** | **73.67 ± 0.42%** | **73.19 ± 0.46%** | **+8.27\* (all `p ≤ 1.09e-5`)** | **110.0 ± 2.5 s (`1.80×`)** | **149.4 ± 4.0 s (−55.9%)** | **52.78 ± 5.09%** |

Across all 7 canonical arms, **only `LB 4/1 (Agent-v10)` and `Original 3/3` survive on the Pareto frontier**:
- Relative to the strongest native baseline (`Original 3/3`), 3-seed `LB 4/1 (Agent-v10)` retains **96.7%** of peak accuracy (`−2.53 pp [−4.73, −0.33]`) while running **1.80× faster** (`[1.71, 1.89]`; **2.33×** vs. `4/4`) and cutting GPU-seconds per solved issue by **−42.5%** (**−55.9%** vs. `4/4`).
- All three independent seeds (`74.0% / 73.8% / 73.2%`, `99.0%–99.2%` distinct patches) empirically dominate `Original 2/2` (`72.0% @ 152.4 s`) in 2D accuracy–latency space — non-inferior/higher accuracy (seed-42 `+2.00 pp`, `p = 0.154`) paired with a **1.38×** speedup and **−29.4%** lower Cost/Solved.
- All development screening used a stratified 50-task dev split (`pilot50`); every headline result replicates cleanly on the strictly disjoint **Blind-450** holdout (`Full 500 \ pilot50`, `N=450`).

---

## Proof It Is Not Just Distillation Data: The Equal-Budget Causal Control

Could standard tied-loop 1/1 distillation on the exact same 35M KL tokens achieve the same result? We tested this directly with **Distilled 1/1 (35M)**:
- **Token-for-token identical stream:** `24,018,228 + 11,016,830 = 35,035,058` KL tokens (`max|Δ teacher_ce| = 0.00000000` across all 44 logged Stage-2 steps), using the same optimizer and cosine LR schedule as LoopBridge (without a separate LR sweep).
- **More trainable capacity:** `+28.17%` *more* trainable parameters than LoopBridge (`78.23M` vs. `61.04M`, adding pre-loop layers 0–5 LoRA alongside decode LoRA).
- **Identical serving throughput:** `280.3 tok/s` vs. `283.7 tok/s`.

The separation is unambiguous (isolating the joint causal benefit of `4-pass prefill + Global-3 KV folding` over `1-pass prefill + pre-loop LoRA`):
1. `Distilled 1/1 (35M)` stalls at **65.40% @ 161.5 s** — trailing `LB 4/1 (Agent-v10)` by **−8.27 pp across 3 seeds** (`s42`: `−8.60 pp`, exact two-sided McNemar **`p = 1.27e-6`**; all 16 comparisons vs. `Distilled 1/1` across Full 500 and Blind-450 [paper Table 1] survive Holm–Bonferroni correction at `max p_adj = 4.65e-3 < 0.01`) and **1.47× slower latency**.
2. Even **zero-SWE-data `LB 4/1 v8`** (trained on only 24M single-turn general tokens) beats 35M-SWE `Distilled 1/1` by **+6.20 pp (`p = 6.39e-4`)** and **1.22× faster latency**.
3. **Long-context cliff (`≥128K`, `N=60`, exogenous `Orig 4/4` buckets):** On tasks exceeding `128 KiB` (`131,072` tokens), 35M tokens of tied-loop distillation give `Distilled 1/1` **strictly +0.00 pp** over bare `Original 1/1` (`35.0%` vs. `35.0%`), whereas `LB 4/1 (Agent-v10)` reaches **52.8% ± 5.1% (+17.8 pp)**, statistically matching `Orig 2/2` (`51.7%`) and `Orig 3/3` (`55.0%`) within sampling variance.
4. **Controlled-difficulty `Common-239` proof:** Restricting to the exact 239 bugs solved by all 7 seed-42 arms, `Orig 1/1` burns `37.4K` tokens (`127.7 s`), `Distilled 1/1` burns `28.7K` tokens (`97.0 s`, still slower than `Orig 2/2`'s `96.0 s`), while `LB 4/1 (Agent-v10)` solves the same bugs in **20.5K tokens (`70.2 s`)** — matching `Orig 4/4`'s `19.6K` tokens at 2.56× higher throughput.

---

## Two Engineering Lessons & Honest Negative Results

1. **The vLLM V1 `PIECEWISE` CUDA Graph Prefill Bug (Affected 39.4% of Multi-Turn Steps):** When vLLM V1 captures its 51 `PIECEWISE` CUDA graphs for short prefills (`≤512` tokens), it builds dummy batches with `num_reqs == num_tokens` (`1 tok/req`). Naive decode-batch detection misclassifies those graphs as pure decode — silently running 1-pass LoopBridge+LoRA instead of 4-pass frozen prefill on short non-cached multi-turn tool outputs (`18,897 / 47,909` = **39.4%** of SWE-bench turns). Pinning `PIECEWISE` capture/replay and `1`-token APC suffixes (via a shared-pool twin `G_full` graph) to frozen 4-pass prefill restored `0.0000` logprob parity at full decode speed (`3.41` vs. `8.70 ms/tok` = `2.55×`).
2. **Off-Policy Suffix Poisoning vs. 100% On-Policy Teacher Rollouts (+10.0 pp):** Distilling on offline external-model trajectories (`Off-Policy v9`) degraded `pilot50` from `74.0%` down to `70.0%` (`teacher_ce = 0.53–0.66`). Keeping strictly decontaminated prefixes (`0/500` issues, `0/500` commits, `0/12` repos) and regenerating **100% on-policy teacher suffixes** (`Agent-v10`, `11.0M` KL tokens, `3.4 GPU-h`) jumped `pilot50` by **+10.0 pp** to `80.0%`.
3. **Three Falsified Branches (So Others Don't Waste GPU Hours):**
   - **`LB 4/2` on `m=4` backbones:** Both `r=0` and 32M-trained `4/2` bridges are Pareto-dominated on SWE-bench by native `Orig 2/2` and 1-pass `LB 4/1`.
   - **Length-threshold switching (`T=64K`, `4/1 → 4/4`):** Failed via *bandwidth inversion* (`39.4%` of generated tokens fall `≥64K` at `9.84 ms/tok`, pushing weighted latency `+50.1%` slower than static `4/1` and slower than `Orig 2/2`).
   - **Zero-oracle text-only Test-Time Scaling (`Best-of-2/3`):** Despite high oracle coverage (`pass@2 = 78.3%`, `pass@3 = 80.8%`), static text-only diff judging stalled at `74.8% / 75.0%` (`0.8%` pairwise diff match, `42.9%–45.5%` win rate on parsed disagreements — worse than random). Closing the remaining `73.7% → 80.8%` gap requires execution-guided sandbox test verification, or lossless **Self-Speculative LoopBridge** (where preliminary pure 1-pass Leviathan acceptance probes measure `92.0%–95.3%`, stabilizing at `92%–93%` out to `139K`).

---

## Social / X Thread (6 Posts)

1. **Hook:** Why is a 1-pass coding agent *slower* than a 2-pass agent on SWE-bench Verified? Because of the **Token-Inflation Tax**: weak 1-pass decoders run `2.5×` faster per token (`281 tok/s`), yet burn **130 steps / 52.7K tokens** thrashing — ending up slower than 2/2 (`188s` vs `152s`) at `58.8%`. LoopBridge 4/1 breaks the tax: **73.7 ± 0.4% (96.7% of peak native 3/3's 76.2%) at 110s** (`1.80×` faster & `−42.5%` Cost/Solved vs `3/3`; **−55.9%** vs `4/4`). *(Attach `paper/figs/fig_swe_pareto_causal.png`)*
2. **Causal Proof:** Skeptical that it's just distillation data? We trained a token-for-token **Equal-Budget `Distilled 1/1` (35M KL tok)** with **+28.2% MORE trainable params** (`78.2M` vs `61.0M`) at identical `280 tok/s`. Result: `Distilled 1/1` stalls at **65.4% @ 162s** (`+0.0 pp` at `≥128K`!). LoopBridge 4/1 beats it across all 3 seeds by **+8.3 pp** (all `p ≤ 1.1e-5`, `s42 p=1.27e-6`) and **1.47× faster**. Even zero-SWE `LB 4/1 v8` beats 35M-SWE `Distilled 1/1` by `+6.2 pp*`!
3. **Mechanism (`Common-239`):** On the exact 239 bugs solved by all 7 seed-42 arms (same difficulty, same `~292 tok/s` hardware row): `Orig 1/1` emits `37.4K` tok (`128s`), `Distilled 1/1` emits `28.7K` (`97s`), and `LB 4/1` drops to **20.5K tok (`70s`)** — matching `Orig 4/4` (`19.6K`) at `2.56×` throughput. *(Attach `paper/figs/fig_swe_mechanism_decomp.png`)*
4. **Systems Lesson:** We caught a nasty vLLM V1 bug in multi-turn serving: `PIECEWISE` CUDA Graph capture builds dummy `1 tok/req` batches (`num_reqs == num_tokens`), tricking decode detectors into capturing `≤512`-tok prefills as 1-pass decode! That hit **39.4%** of multi-turn SWE-bench turns. Pinning `PIECEWISE` + `1`-tok APC suffixes (twin `G_full`) to frozen 4-pass prefill restores `0.0000` logprob parity.
5. **Distillation Lesson:** Never KL-distill on offline external-model trajectories (`−10.0 pp` off-policy suffix poisoning on our 50-task dev split). Keep strictly decontaminated prefixes (`0/500` overlap, `0/12` repos) and sample **100% on-policy** suffixes from the frozen `4/4` teacher (`+10.0 pp`, `3.4 GPU-h`).
6. **Honest Negatives + Release:** We also share 3 falsified branches (`4/2` on `m=4`, `T=64K` adaptive switching bandwidth inversion, and zero-oracle text diff judging scoring `43%–46%` on disagreements). Updated arXiv paper, 3-seed data, and vLLM fix live at `github.com/yanghu819/loopbridge`!
