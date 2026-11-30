# Reproducing the paper

> **Quick jump:** [Main-text map](#main-text-results-and-where-they-come-from) · [Environment & data](#environment-models-data) · [Provenance](#provenance) · [Training](#training-one-b300-node-18-gpus-per-run) · [Evaluation](#evaluation) · [Appendix map](#appendix-elements--source)

The paper's numbers come from these places, all in this commit:

1. **Per-item scores** (`ouro/results/items/`): one file per evaluation run used by the paper (item id → score).
   `python ouro/scripts/paper_numbers.py compute` recomputes every paired comparison, interval and mean in the tables
   and text (paired bootstrap, 5,000 resamples, seed 0) and writes `ouro/results/paper_numbers.json`. It needs numpy and math-verify (Python 3.10+;
   MATH-500 answers are scored with math-verify).
2. **Timing records** (`ouro/results/e2e/`, `ouro/results/throughput-sb4/`): the end-to-end timing table, time ratios
   and decode throughput, also recomputed by `paper_numbers.py compute`.
3. **Decision-model records** (`ouro/results/lev/`): per-depth LevBench development outputs for the Lev appendix.
4. **26.4B sparse-MoE Day-0 vLLM & multi-turn agentic records** (`inkling/results/eval_official_exact_avg4.json`, `eval_official_align_topp1.json`, `eval_official_exact.json`, `eval_vllm_*.json`, `vllm_sse_*.json`, `poisson_saturated_rebuttal.json`, `systems_rebuttal/`, `eval_browsecomp_plus_v2.json`, `eval_tau2_bench_v2_avg4.json`, `eval_tau2_bench_v2.json`, `multiturn_systems_iex_b300.json`, `multiturn_systems_b300.json`, `eval_bfcl_v4_full.json`, `eval_swebench_high200_v2.json`):
   per-item official-exact scores (`GPQA Diamond` 198, `LiveCodeBench v6` 175, `MRCR v2 8n 256K–512K` 100,
   `GraphWalks BFS 256K` 100, `LongBench v2 1M` 503; **31 full `5×avg@4` arms = 133,424 rollouts**: 24 variable-depth `n≥2` arms
   [103,296 rollouts including the complete 4-cell `2×2` causal factorial, matched `KV-Only 3/3` & `r=64`/`r=128` full-LoRA twins, one `0.042%` `0%`-synthetic
   universal multi-depth adapter serving `4/3`, `4/2`, `3/2`, and 3-way Plato's Key ablation], 3 `Inkling-2-Mini` arms
   [12,912 rollouts], and 4 `TML-varloop n=1` control & KV-map ablation arms [17,216 rollouts]), uncapped `top_p=1.0` official
   card alignment (all 6/6 native models = 18/18 cells + flagship LoopBridge), isolated single-GPU Day-0 vLLM Blackwell timing (`512..256K`), PyTorch–vLLM numerical parity (`9/9` step-0,
   `96.8–97.9%` 31-step), moderate & engine-saturated async Poisson serving (`4K`/`64K`), measured KV-cache capacity (`0`
   preemptions), plus full **BrowseComp-Plus** (`N=830`, 16 arms, external `Qwen3-32B-FP8` blind judge, 0/9,500 parse errors),
   full **τ²-bench avg@4** (`N=278×4`, 13 balanced `k=4` arms = 14,456 episodes), isolated 1×B300 live `Policy I-exact` 8-scenario grid (83.74% vs. 83.74% APC), official full-4-split **BFCL v4** (`N=800`, 11 arms = 8,800 executable episodes), and official APC-ON **SWE-bench Verified** (`N=155`, 9 arms = 1,395 episodes).
   `uv run --with numpy --with matplotlib python inkling/make_figs.py` recomputes every 26.4B and multi-turn item-clustered paired
   bootstrap 95% / Holm-Bonferroni CI (5,000 resamples, seed 0) and redraws Figures 3, 4, 15, and 16.

`ouro/scripts/paper_figs.py` draws Figures 1–2, 5–9, and 11–14 (plus generated Ouro tables) from `paper_numbers.json`.

## Main-text results and where they come from

| Paper item | `paper_numbers.py` function | Runs (launcher in `ouro/runs_scripts/`) |
|---|---|---|
| Figure 1 (`fig_tps_teaser`: Ouro-2.6B 11-bench avg + overall TPS & 26.4B Inkling-2 Pareto) | `aligned_cells`, `time_breakdown`, `inkling/results/eval_official_exact_avg4.json`, `vllm_sse_vl_*.json` | `launch_aligned.sh`, `time_controls.sh`, `time_sweep.sh`, Inkling Day-0 vLLM evals/timing (`paper_figs.fig_tps_teaser`) |
| Figure 2 (Asymmetric loop inference & LoopBridge architecture `fig0_method`, pseudocode in Figure 10 / Appendix E) | `time_breakdown` | `ouro/adapter_model.py`, `ouro/batched.py`, `inkling/vllm_loopbridge.py` |
| Figure 3, Section 5.2 (`fig_inkling_main`: 26.4B Inkling-2 single-turn Pareto frontier; matched KD controls in Fig. 16 / App. N) | `inkling/make_figs.py` | `inkling/train_inkling.py`, `inkling/eval_vllm.py`, `inkling/bench_vllm_timing.py` |
| Figure 4, Section 5.3 (`fig_multiturn_agentic`: BrowseComp-Plus `N=830`, `τ²-bench avg@4`, 1×B300 live Policy I-exact grid; Tables 23–27: Appendix O) | `inkling/make_figs.py` | `inkling/eval_browsecomp_plus.py`, `inkling/eval_tau2_bench.py`, `inkling/bench_multiturn_systems.py`, `inkling/eval_bfcl_multiturn.py`, `inkling/eval_swebench_verified.py` |
| Table 1, Sections 5.2–5.3 (`tab:inkling_pareto`, unified 26.4B single-turn & agentic Pareto summary) | `inkling/make_figs.py` | `inkling/eval_vllm.py`, `inkling/eval_browsecomp_plus.py`, `inkling/eval_tau2_bench.py` |
| Table 2, Section 5.4 (`tab_main_pareto`, Ouro-2.6B Pareto vs. Original `n/n`; Distilled r16/r80 & ablations in Tables 17–18 / App. L) | `main_table`, `main_gains`, `ablations`, `lr_check`, `lora80` | `launch_aligned.sh`, `seed_main.sh`, `launch_x26_distill.sh`, `launch_variant.sh lora`, `ablate_tokens.sh` |
| Appendix Figures 5–6 & Table 4 (per-request time split & batch-1 1-loop bar check) | `time_breakdown`, `budget_pairs`, `time_matched` | `time_controls.sh` (folded maps `a<m>x<n>pm`) |
| Appendix Figure 7 & Tables 5–7 (prefill depth sweep & trainable prefill, Appendix B) | `depth_sweep`, `depth_gains`, `same_weights`, `plateau`, `prefill_trainable` | `sweep_depth.sh`, `launch_variant.sh wide / w8 / prefill`, `seed_main.sh ARM=a CELLS="11 12"` |
| Appendix Figure 8 & Table 9 (per-domain 4×4 breakdown `fig_taskmap_domains` & all 11 benchmarks) | `aligned_cells` | `launch_aligned.sh` grid evaluations |
| Appendix Tables 12–14 & Figure 9 (Ouro-1.4B & Thinking models) | `main_table_14`, `equal_aligned`, `same_weights` | `launch_aligned_more.sh`, `eval_think_aligned.sh`, `launch_t26df.sh` |
| Appendix Figures 11–13 & Tables 15–16 (B=1/8/32 wall-time frontiers, Thinking batched GSM8K & 8K decode microbenchmark) | `time_breakdown`, `batched_serving`, `thinking_batched`, `think_frontier`, `throughput` | `time_controls.sh`, `time_batch.sh`, Thinking continuous-batching runs, `tput_*.sh` |
| Appendix Figure 14 & Table 19 (Lev decision models, Appendix M) | `lev` | Lev scripts (`ouro/lev/train_rd.sh`, `lev_mn.sh`) |
| Appendix Table 6 (Trainable prefill, Appendix B) | `prefill_trainable` | `launch_variant.sh prefill / w8` (`SEED=2,3`) |
| Appendix L (Design variants: unrestricted key maps & fixed-depth `m=4` LoRA) | `main_table`, `CMP` (`Table 5`), `time_breakdown`, `batched_serving` | `launch_variant.sh fixed4`, `launch_v.sh` |
| Appendix H (MATH-500 exemplar check & Table 10 reproduction) | `repro`, `CMP` rows "Aligned MATH" | `math0_q.sh ARM=a` |

Every number quoted in the text has a check in `paper_numbers.py`; `compute` prints `!!` next to any that disagrees.

To regenerate the per-item scores themselves you need GPUs: train the LoopBridge adapters, run the evaluations, then
`python ouro/scripts/paper_numbers.py export RUNS_DIR` collects exactly the items the paper uses.

## Environment, models, data

```bash
cd environments/ouro && uv sync && cd ../..          # core runtime: torch, transformers 4.x (Ouro), datasets, numpy, scipy
```

The pinned `environments/ouro/pyproject.toml` / `uv.lock` covers the core PyTorch/Transformers/RULER/LongBench runtime.
Evaluation and paper scripts additionally use `lm-eval`, `evalplus`, `math-verify`, and `matplotlib` (for CPU-only
verification of every paper number and figure, `uv run --with numpy --with math-verify python ouro/scripts/paper_numbers.py compute`
and `uv run --with numpy --with matplotlib python ouro/scripts/paper_figs.py` require no GPU or `uv sync`).

- **Released LoopBridge Checkpoints (ModelScope, public, SHA256-verified — 16 adapters):**
  [`https://modelscope.cn/models/torushy/LoopBridge`](https://modelscope.cn/models/torushy/LoopBridge)
  (8 Ouro adapters: `ouro-2.6b/loopbridge`, `loopbridge-wide`, `loopbridge-onecache`; `ouro-2.6b-thinking/loopbridge`, `loopbridge-onecache`; `ouro-1.4b/loopbridge`, `loopbridge-onecache`; `ouro-1.4b-thinking/loopbridge-onecache`; plus 8 26.4B sparse-MoE adapters: flagship KV-Only `tml-d24-varloop/loopbridge-4x3-kvonly-12m`, `loopbridge-4x2-kvonly-12m`; `loopbridge-3x2-v2-48m`, `loopbridge-3x1-v2-48m`, `loopbridge-3x1-24m`; `inkling-2-mini/loopbridge-3x2-v2-48m`, `loopbridge-3x2-24m`, `loopbridge-3x1-24m`).
- **Prepared Distillation & Long-Context Eval Data (ModelScope, public, GPQA-free):**
  [`https://modelscope.cn/datasets/torushy/LoopBridge-Data`](https://modelscope.cn/datasets/torushy/LoopBridge-Data)
  (`mix-data-48m.tar.gz`, `bench.tar.gz`, `bench-mini.tar.gz`).
- **Base Models (Hugging Face / ModelScope):**
  `ByteDance/Ouro-2.6B` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-2.6B)),
  `ByteDance/Ouro-1.4B` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-1.4B)),
  `ByteDance/Ouro-2.6B-Thinking` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-2.6B-Thinking)),
  `ByteDance/Ouro-1.4B-Thinking` ([ModelScope](https://modelscope.cn/models/bytedance-community/Ouro-1.4B-Thinking)),
  `thinkingmachines/TML-d24-varloop-research` ([Hugging Face](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)),
  `thinkingmachines/Inkling-2-Mini` ([Hugging Face](https://huggingface.co/thinkingmachines/Inkling-2-Mini)).
- Training mix (48M KL tokens): `ouro/prepare_mix.py` (OpenThoughts, Tulu SFT, LongAlpaca, FineWeb-Edu; base models),
  `ouro/scripts/prepare_think_mix.py` (same samples in the thinking chat template).
- Benchmarks: `ouro/prepare_full_qa.py` (RULER 4K/8K/16K, 13 tasks x 500 rows), `ouro/prepare_helmet.py` (HELMET),
  `ouro/runs_scripts/mk_bench_mini.py` (the 1,108-row HELMET and 260-row RULER subsets). GSM8K, MMLU, MMLU-Pro,
  ARC-Challenge, BBH, HellaSwag, Winogrande, HumanEval+, MBPP+ and MATH-500 come from lm-evaluation-harness
  (`ouro/lmeval_tasks/` adds the zero-shot thinking tasks, evalplus local wrappers and MATH-500). MATH-500 is scored on
  the final answer (last `\boxed{}`, else the Minerva closing sentence) with `math-verify` (`paper_numbers.py boxed`),
  not with lm-eval's strict Minerva sentence match.

The launchers assume the layout `M=/dev/shm/big-small-ouro` (models in `$M/model-2.6b`, …, data in `$M/mix-data-48m`,
benchmarks in `$M/bench`, outputs in `$M/runs`); change `M` at the top of a launcher to move it. GPQA-Diamond is read
from a local CSV (`$M/gpqa-data/`, not redistributed) and IFEval from `$M/ifeval-data/` (task definitions in
`ouro/lmeval_tasks/gpqa_n_shot_local`, `ifeval_local`).

## Provenance

`ouro/results/provenance/` traces paper results to their runs: run manifests, evaluation configurations and software
versions, times, cleaned evaluation logs, and model outputs, together with training configurations, logs, and
checkpoint hashes for the main and ablation models (see [`ouro/results/provenance/README.md`](ouro/results/provenance/README.md)). Regenerate with
`python ouro/scripts/provenance.py RUNS_DIR OUT_DIR` on each evaluation machine.

## Training (one B300 node, 1–8 GPUs per run)

| checkpoint | used for | launcher |
|---|---|---|
| Ouro-2.6B LoopBridge `X26-a-universal` (`arm a`, main method) | Table 2, Figures 1–2, Figure 8, Table 9, Appendix A/B/D/K | `launch_aligned.sh` (seeds 2/3: `ARM=a seed_main.sh`) |
| Ouro-2.6B wide-depth & trainable-prefill adapters `X26-a-wide`, `X26-a-w8`, `X26-a-pf8` | Figure 7, Tables 5–7 (Appendix B) | `launch_variant.sh wide / w8 / prefill` (`SEED=2,3`) |
| Ouro-2.6B LoopBridge ablations `X26-a-lora`, `X26-a-lora-r80`, `X26-a-fixed4` | Table 18a (rank 16 / rank 80 maps-frozen), Appendix L (fixed `m=4` LoRA) | `launch_variant.sh lora` (`RANK=80`), `launch_variant.sh fixed4` |
| Ouro-1.4B and Thinking LoopBridge `O14-a-`, `T26-a-universal` | Table 8, Table 12, Figure 9, Table 14, Figure 12, Table 16 | `launch_aligned_more.sh 14 / think`, `eval_think_aligned.sh`, `seed14.sh`, `think_seed.sh` |
| Ouro-2.6B / 1.4B / Thinking one-cache LoopBridge `X26-S-universal`, `T26-S-universal`, `O14-S-universal` (`arm S`) | Table 18a/b (`tab_build`, `tab_tokens`), Table 13 (`tab:models`), Figure 13 (`fig2_frontier`), Appendix K/L | `launch_s.sh`, `launch_think.sh`, `ablate_tokens.sh` |
| LoRA distillation baseline `T26-Df-native22` (`arm D`, Thinking 2/2) | Table 14, Figures 9 & 13, Table 16, timing | `launch_t26df.sh` |
| LoRA distillation baselines `X26-{E,D,H}48f-*`, `O14-{E,D}48f-*` (base 1/1, 2/2, 3/3) | Table 17, Table 18c (`tab_lr`), Table 12, Figures 6 & 11, Table 15 | `launch_x26_distill.sh ARM GPUS PORT first` (`SIZE=14`, `RANK=80`, `LRS=0.3/3`), `after_x26_distill.sh` |
| Unrestricted key-map variant `X26-V` | Appendix L (unrestricted vs. RoPE-commuting key maps against one-cache LoopBridge) | `launch_v.sh` |
| Lev continuations (untied arm and control, four seeds, 2× control) | Figure 14, Table 19 (Section 5.4 & Appendix M) | `ouro/lev/train_rd.sh`, `ouro/lev/after_train.sh`, `lev_mn.sh`, `lev_mn_seeds.sh` |

## Evaluation

A configuration is a *condition* string: `native<n>` (Original `n/n`: unmodified model, `n` loops for prefill and decode), `a<m><n>`
(or `a<m>x<n>pm` with folded maps for timing: LoopBridge, prefill `m`, decode `n`), or `S<m><n>` (one-cache LoopBridge);
`E`/`D`/`H` are the tied-loop distillation baselines (`1/1`, `2/2`, `3/3`) and `V` is the Appendix L unrestricted key-map variant.

```bash
# lm-evaluation-harness through our runner
./ouro/runs_scripts/lm1.sh GPU X26-a41-math0shot - "path=$M/model-2.6b,condition=a41,checkpoint=$CK,max_length=16384" \
    "--tasks minerva_math500 --num_fewshot 0"
# RULER / HELMET with our scripts (evaluate_bench.py)
MODEL=$M/model-2.6b DATA=$M/bench BENCHES='ruler4k ruler8k ruler16k' ./ouro/runs_scripts/bench3.sh X26-a41f a41 $CK GPU 1
```

## Appendix elements → source

The main text (Figures 1–4, Tables 1–2) is mapped in the table at the top of this file; this table maps every appendix
figure and table to its runs and generators.

| Appendix item | runs (launcher) | computed by |
|---|---|---|
| Table 3 (implementation behind each result) | — | prose table in `paper/latex/main.tex` |
| Appendix A: Figure 5 (`fig_time`), Table 4 (`tab_time`, per-request time distributions), Figure 6 (`fig_sametime`, paired 1-loop bar chart) | `time_controls.sh`, `time_sweep.sh`, `time_set2.sh`, `time_math0.sh`, `time_helmet.sh` | `paper_numbers.py` `time_breakdown` → `paper_figs.py fig_time`, `tab_time`, `fig_sametime` |
| Appendix B: Figure 7 (`fig_depth`), Table 5 (`tab_plateau`), Table 6 (`tab_prefilltrn`), Table 7 (`tab_depthwide`) | `launch_variant.sh prefill / w8 / wide`, `sweep_depth.sh` | `prefill_trainable`, `plateau`, `depth_sweep` → `fig_depth`, `tab_plateau`, `tab_prefilltrn`, `tab_depthwide` |
| Appendix C: Table 8 (`tab_depth14`, Ouro-1.4B prefill depth) | `launch_aligned_more.sh 14` | `depth_sweep_14` → `tab_depth14` |
| Appendix D: Figure 8 (`fig_taskmap_domains`, 4-domain `(m,n)` strip), Figure 9 (`fig_equal`, Ouro-2.6B-Thinking 4/2), Table 9 (`tab_aligned`, full 4×4 LoopBridge grid) | `launch_aligned.sh`, `eval_think_aligned.sh`, `launch_t26df.sh` | `aligned_cells`, `equal("a")` → `fig_taskmap_domains`, `fig_equal`, `tab_aligned` |
| Appendix E: Figure 10 (LoopBridge PyTorch pseudocode) | — | `ouro/adapter_model.py`, `ouro/single_bank.py` |
| Appendix G: training details & 13-gram overlap audit | `ouro/scripts/overlap_audit.py` | `overlap_check` (`ouro/results/overlap/mix-data-48m.json`) |
| Appendix H: Table 10 (`tab_repro`, Ouro-2.6B 4/4) & Table 11 (`tab_official_align`, official uncapped `top_p=1.0` & BM25 alignment audit) | `raw_q.sh`, `math0_q.sh ARM=a`, `evalplus_q.sh`, `run_official_align_a2.sh` | `repro`, `eval_official_align_topp1.json`, `eval_browsecomp_plus_v2.json` |
| Appendix I: Table 12 (`tab_main14`, Ouro-1.4B), Table 13 (`tab:models`, fixed-decoder comparison) | `launch_aligned_more.sh`, `launch_s.sh`, `launch_think.sh`, `seed14.sh` | `main_table_14`, `same_weights` → `tab_main14` |
| Appendix J: Table 14 (`tab_equal_26B-T`, Figure 9 in numbers) | `eval_think_aligned.sh`, `launch_t26df.sh` | `equal("a")` → `tab_equal("2.6B-T")` |
| Appendix K: Table 15 (`tab_batched`), Figure 11 (`fig_batched`, B=1/8/32 frontiers), Table 16 (`tab_tbatched`), Figure 12 (`fig_tbatched`), Figure 13 (`fig2_frontier`) | `time_controls.sh`, `time_batch.sh`, `batch_set2.sh`, `time_batch_think.sh`, `tput_sb.sh`, `tput_aligned.sh`, `tput_ctx.sh`, `tput_batch.sh`, `e2e_latency.py` | `time_breakdown`, `batched_serving`, `thinking_batched`, `think_frontier`, `throughput`, `appendix_checks` → `fig_batched`, `tab_batched`, `tab_tbatched`, `fig_tbatched`, `fig2_frontier` |
| Appendix L: Tables 17–18 (`tab_ouro_controls`, `tab_ablate`), unrestricted key maps & fixed-depth `m=4` LoRA | `launch_v.sh`, `launch_s.sh`, `launch_variant.sh fixed4`, `launch_x26_distill.sh`, `ablate_tokens.sh` | `main_table`, `ablations`, `lr_check`, `lora80` → `tab_main`, `tab_build`, `tab_tokens`, `tab_lr` |
| Appendix M: Table 19 (`tab_lev`) & Figure 14 (`fig_lev`, Lev decision models, both directions) | `ouro/lev/train_rd.sh`, `ouro/lev/after_train.sh`, `lev_mn.sh`, `lev_mn_seeds.sh` | `lev` → `tab_lev`, `fig_lev` |
| Appendix N: Figures 15–16 (`fig_inkling_speed`, `fig_inkling_controls`), Tables 20–22 (31 full `5×avg@4` 26.4B sparse-MoE arms in Day-0 vLLM) | `inkling/prepare_data_v3.py`, `prepare_data_v4_gkd.py`, `train_inkling.py`, `prepare_official_exact.py`, `eval_vllm.py`, `bench_vllm_timing.py` | `inkling/make_figs.py` (reads `inkling/results/eval_official_exact_avg4.json`, `eval_official_exact.json`, `eval_vllm_*.json`, `vllm_sse_*.json`) |
| Appendix O: Tables 23–27 (Multi-turn & agentic serving: BrowseComp-Plus `N=830`, `τ²-bench avg@4` [14,456 eps], 1×B300 live Policy I-exact grid, official full-4-split BFCL v4 [8,800 eps], APC-ON SWE-bench Verified `N=155` [1,395 eps]) | `inkling/eval_browsecomp_plus.py`, `eval_tau2_bench.py`, `bench_multiturn_systems.py`, `eval_bfcl_multiturn.py`, `eval_swebench_verified.py`, `swe_gold_verify.py` | `inkling/make_figs.py` (reads `eval_browsecomp_plus_v2.json`, `eval_tau2_bench_v2_avg4.json`, `multiturn_systems_iex_b300.json`, `eval_bfcl_v4_full.json`, `eval_swebench_high200_v2.json`) |
| Appendix P: Reproducibility, from-scratch re-runs & single-bank exactness checks | `verify_q.sh`, `ouro/scripts/verify_compare.py`, `check_aligned_runner.py`, `single_bank_check.py`, `check_replay_scorer.py` | `ouro/results/verify_rerun.txt` |
| Paper PDF and arXiv package | — | in order: `paper_numbers.py compute`, `paper_figs.py`, `inkling/make_figs.py`, `paper/build_arxiv.py` |

### 26.4B Sparse-MoE Day-0 vLLM Commands (`inkling/`)

Requires Thinking Machines' Day-0 vLLM Blackwell environment (`vllm`, `PyTorch 2.14+cu130`, NVIDIA B300):

```bash
# 1. Unit-test official scorers (CPU, no GPU required)
PYTHONPATH=. python inkling/test_scorers.py

# 2. Verify every 26.4B paired bootstrap 95% / Holm CI & redraw Figures 3, 4, 15, and 16 (CPU, no GPU required)
uv run --with numpy --with matplotlib python inkling/make_figs.py

# 3. Prepare exact official 256K-1M evaluation splits (GPQA, LCB v6, MRCR, GraphWalks, LongBench v2)
python inkling/prepare_official_exact.py --model-path /path/to/TML-d24-varloop-research --output ./eval_official_exact

# 4. Train flagship pure-prompt KV-Only LoopBridge (lora_rank=0, 0.017%-0.025% params, 0% decode drift)
torchrun --nproc_per_node=8 -m inkling.train_inkling \
    --model-path /path/to/TML-d24-varloop-research --data /path/to/train_varloop_v5_onpolicy_t4/train.jsonl \
    --output ./runs/vl_lb_4_3_kvonly_12m --mode loopbridge --cells 4x3 --teacher-passes 4 \
    --pass-pairing anchored --lora-rank 0 --kv-map-layers global --no-router --no-attnres --no-rel-sink --jsd-beta 0.0 \
    --length-bucket --stop-tokens 12000000 --planned-tokens 12000000 --save-every-m 6,12

# 5. Serve zero-overhead folded LoopBridge in Day-0 vLLM & evaluate / benchmark throughput (512..256K)
python -m inkling.vllm_loopbridge serve --model /path/to/TML-d24-varloop-research --mode loopbridge \
    --checkpoint ./runs/vl_lb_4_3_kvonly_12m/checkpoint-12m.pt --m 4 --n 3 --pass-pairing anchored --port 8000
python inkling/eval_vllm.py --urls http://127.0.0.1:8000 --model /path/to/TML-d24-varloop-research \
    --data ./eval_official_exact --output ./eval_out \
    --benches gpqa_diamond_high livecodebench_v6_high mrcr_8n_256k_512k graphwalks_bfs_256k longbench_v2_1m
python inkling/bench_vllm_timing.py --url http://127.0.0.1:8000 --model /path/to/TML-d24-varloop-research \
    --label vl_lb_4_3_kvonly_12m --output ./timing.json
```

`paper_numbers.py compute` checks every number quoted in the text against hard-coded expectations and reports any
mismatch with `!!` (must end with `0 printed values differ`).

## Helpers

`grid_worker.sh` (queue runner), `wait_gpus.sh` (start a job when `K` GPUs are free), `lm1.sh` (one
lm-evaluation-harness job), `bench3.sh` (RULER / HELMET shards), `run_mix2.sh` (training), `mk_code_local.py` and
`mk_gpqa_local.py` (local task files), `ouro/lev/levbench_compare.py` (Lev comparisons), `launch_think_o.sh` (shared
answer KV, Thinking). Queue files recording the grid runs are in `ouro/runs_scripts/queues/`, and remaining legacy
training-arm branches are documented in [`docs/DEPRECATED.md`](docs/DEPRECATED.md).

## What is not here

Raw lm-evaluation-harness sample files (16 GB) and checkpoints are not in the repository; the per-item scores are
sufficient to verify every statistic, and the commands above regenerate the rest. Timing depends on the GPU (one NVIDIA
B300 for every timing in the paper).
