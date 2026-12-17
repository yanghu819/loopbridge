# Third-Party Notices

This repository is licensed under the [MIT License](LICENSE). The following third-party components and integrations retain their respective upstream licenses:

- **`third_party/ouro/`**: Adapted from ByteDance's Ouro implementation (Apache License 2.0). See [`ouro/licenses/`](ouro/licenses/).
- **`inkling/vllm_loopbridge.py`**: Runtime serving patch adapted from vLLM / Thinking Machines' Inkling-2 vLLM engine (`vllm.models.inkling2`, Apache License 2.0). See [`inkling/licenses/README.md`](inkling/licenses/README.md).
- **`inkling/eval_tau2_bench.py`**: Integrates Sierra Research's [`tau2-bench`](https://github.com/sierra-research/tau2-bench) orchestrator, environments, and evaluators (MIT License). See [`inkling/licenses/README.md`](inkling/licenses/README.md).
- **Upstream Base Models & Benchmarks**: Base model weights (`ByteDance/Ouro-*`, `thinkingmachines/TML-d24-varloop-research`, `thinkingmachines/Inkling-2-Mini`) and external benchmark suites (`SWE-bench Verified`, `GPQA Diamond`, `LiveCodeBench`, `MRCR`, `GraphWalks`, `LongBench`, `BrowseComp-Plus`, `tau2-bench`, `RULER`, `HELMET`, `LevBench`) are not redistributed here and remain subject to their upstream licenses.
