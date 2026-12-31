# Third-Party Notices & Attributions (`inkling/`)

LoopBridge itself is licensed under the **MIT License** (see root `LICENSE`).
The files under `inkling/` integrate or adapt the following open-source benchmarks and serving components:

1. **vLLM / Thinking Machines Inkling-2 vLLM Engine** (`inkling/vllm_loopbridge.py`)
   - Upstream: https://github.com/vllm-project/vllm (Thinking Machines' `vllm.models.inkling2`)
   - License: Apache-2.0
2. **BrowseComp-Plus** (`inkling/eval_browsecomp_plus.py`)
   - Upstream: https://github.com/texttron/BrowseComp-Plus (Chen et al., ACL 2026)
   - License: Apache-2.0 (official `QUERY_TEMPLATE`, `GRADER_TEMPLATE`, and XOR canary decryption)
3. **tau2-bench** (`inkling/eval_tau2_bench.py`)
   - Upstream: https://github.com/sierra-research/tau2-bench (Barres et al., Sierra Research, ICML 2026)
   - License: MIT (official `tau2` orchestrator, domains, databases, and evaluators)
4. **OpenAI MRCR & GraphWalks** (`inkling/prepare_official_exact.py`, `inkling/scoring.py`)
   - Upstream: https://huggingface.co/datasets/openai/mrcr, https://huggingface.co/datasets/openai/graphwalks
   - License: MIT
5. **LiveCodeBench** (`inkling/prepare_official_exact.py`, `inkling/scoring.py`)
   - Upstream: https://github.com/LiveCodeBench/LiveCodeBench
   - License: MIT
6. **HELMET & RULER** (`inkling/scoring.py`)
   - Upstream: https://github.com/princeton-nlp/HELMET (MIT), https://github.com/NVIDIA/RULER (Apache-2.0; see `ouro/licenses/RULER-Apache-2.0.txt`)
7. **LongBench v2** (`inkling/prepare_official_exact.py`)
   - Upstream: https://github.com/THUDM/LongBench (MIT; see `ouro/licenses/LongBench-MIT.txt`)
8. **SWE-bench / SWE-bench Verified & `inkling/swebench/`** (`inkling/swebench/eval_swebench_minimal.py`, `inkling/results/eval_swebench_verified.json`)
   - Upstream: https://github.com/SWE-bench/SWE-bench (`swebench==4.1.0`, Jimenez et al., 2024; OpenAI, 2024; MIT), optional `mini-swe-agent v2.4.6` baseline prompt/schema (MIT), and Stage-2 prefix inputs from `zgcagi/ZGCM-1.5-Data` (`deepswe_train`, `swe_atlas_qna_train`, `nl2repo_train`; MIT License)
   - License: MIT
