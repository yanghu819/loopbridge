# Deprecated code

The tag `paper-arxiv` points to the clean release commit the arXiv paper and all figures/tables were built from. All
dropped model lines, broken/unused launchers, non-paper result files, and dead helper scripts have been removed from the
working tree (preserved in git history if ever needed).

## Remaining legacy branches in live code

Only the internal legacy training-arm branches below remain inside the core Ouro modules (so we do not disturb the
tested training/evaluation codepaths that produced the paper's checkpoints):

| What | Why it is deprecated | Where |
|---|---|---|
| arms `A`, `B`, `C` (per-cell adapters), `U`, `W` (earlier universal adapters), `T`/`Q` (two-source map), `J`/`K` (shallower prefill models), `F`/`G`/`I`/`L`/`X`/`N`/`Z`/`Y` (early diagnostic/auxiliary arms) | superseded by LoopBridge (`arm a`, aligned caches) and its one-cache variant (`arm S`) | `ouro/adapter_model.py`, `ouro/batched.py`, `ouro/train_batched.py` |

**Active paper arms:** `a` (LoopBridge with aligned caches, the main method), `S` (one-cache LoopBridge, the
memory-saving variant in Table 20a / Appendix L and the 8K microbenchmark in Appendix K), `V` (unrestricted pre-RoPE key-map control, Appendix L via
`ouro/runs_scripts/launch_v.sh`), `a`/`S` with `--freeze-maps` (maps fixed at identity, Table 20a & Appendix L fixed-depth
`m=4` LoRA), and `D`/`E`/`H` (tied-loop LoRA distillation baselines at `2/2`, `1/1`, `3/3`). Optional code branches for
shared answer KV (`O`/`P`) and a gated first-loop branch (`M`) also remain in `ouro/adapter_model.py`.

## Removed from the repository (available in git history)

- **Dropped non-Ouro model lines:** SenseNova-Loop-9B (`sensenova_bridge.py`, `sensenova_runner.py`, `sn_prepare.py`,
  `launch_sn*.sh`, `sn_*.sh`) and Nanbeige / IQuest-Loop (`looped_bridge.py`, `launch_nbs21.sh`, `nbs_cell.sh`), plus
  their non-paper evaluation files in `ouro/results/`.
- **Stopped / superseded scripts:** refresh decoding (`refresh_model.py`, arm `R`), early standalone evaluators
  (`evaluate_gsm8k.py`, `evaluate_prefix_suffix.py`), speculative decoding check (`spec_agree.py`, `spec_agree.sh`, plus leftover empty `spec-*.log`),
  1.4B batched timing (`time_batch14.sh`), superseded Ouro launchers (`bench2.sh`, `launch_t26d.sh`, `eval_t26d.sh`, `mbpp3_q.sh`, `after_timing.sh`, `controls_first_chain.sh`, `distill_fullsets.sh`), `ouro/runs_scripts/deprecated/` (`a1_fill.sh`, `make_bib.py`),
  `rescore_mbpp_plus.py`, dead `paper_figs.py` plotters (`fig2`, `fig_time`, `fig_sametime`), orphaned `ouro/lmeval_tasks/` templates (`mbpp_plus_3shot_local.yaml`, `gpqa_main_n_shot_local.yaml`), orphaned `ouro/results/lev/Lev-2.6B-read{0,2,4}/` & `throughput-long/native{2,4}sc-1024.json`, and 617 unreferenced per-item/timing files in `ouro/results/items/`.
- **Stopped / superseded 26.4B MoE (`inkling/`) prototypes:** early PyTorch eager evaluator/timer/sampler
  (`eval_inkling.py`, `bench_timing.py`, `run_eval_node.sh`, `sample_onpolicy.py`, `summarize.py`), early v1/v2 data and
  sub-64K eval builders (`prepare_data.py`, `prepare_data_v2.py`, `prepare_frontier_eval.py`, `prepare_official_sec5.py`),
  and pre-isolation/orphaned timing logs (early non-isolated `vllm_sse_*_v3.json`, `vllm_sse_isolated_*.json`) — all superseded by the
  official-exact vLLM pipeline (`prepare_data_v3.py`, `prepare_data_v4_gkd.py`, `prepare_official_exact.py`,
  `vllm_loopbridge.py`, `eval_vllm.py`, `bench_vllm_timing.py`, `bench_poisson_capacity.py`, `make_figs.py`).
- **Superseded early 26.4B agentic prototypes:** early prototype SWE-bench scripts (`eval_swebench_verified.py`,
  `swe_gold_verify.py`, pre-v10 draft JSONs) and BFCL (`eval_bfcl_multiturn.py`, `eval_bfcl_*.json`, `bfcl_score`),
  plus legacy local-simulator `tau2-bench` & cluster queue scripts (`inkling/run_tau2_bench.sh`, `inkling/run_a1_*.sh`,
  `inkling/run_browsecomp_plus.sh`, `inkling/run_official_align_a2.sh`, `inkling/run_tau2_policy_i.sh`,
  `eval_tau2_bench_v2.json`) — superseded by the final Full-500 / Blind-450 SWE-bench Verified results
  (`inkling/results/eval_swebench_verified.json`, Tables 1–2 & Tables 29–31, Section 5.2 & Appendix P), full-scale
  BrowseComp-Plus avg@2 (`N=830×2`), external `Qwen3-235B` `tau2-bench avg@4`, and portable launchers under
  `inkling/scripts/`.
- **Internal operational files:** cluster backup scripts (`backup_*.py`), internal handoff/scratch logs, and orphaned
  figure/table artifacts (`paper/figs/fig_depth_main.*`).
- **Never in this repository:** a training-free untying check on Huginn-0125 (no reliable GSM8K gain; kept only in the
  private cold archive described in [`ARCHIVE.md`](ARCHIVE.md)).
