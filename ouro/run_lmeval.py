"""lm-eval-harness CLI with small transformers compatibility guards for looped models.

- transformers >= 4.56 removed Cache.get_max_length (some remote-code models still call it).
- transformers 5 has no AutoModelForVision2Seq (lm-eval's optional VLM import).
Importing ouro.lmeval_ouro registers --model ouro (our runners: natives and LoopBridge/distilled arms).
"""
import faulthandler
import os
import signal
import sys

# ouro/ holds evaluate.py, which would shadow HF `evaluate` (code_eval metric); strip ouro/ and ensure repo root is on sys.path
_this_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_this_dir)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _this_dir]
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>` dumps every Python stack to stderr

if os.environ.get("OURO_NO_CUDNN_SDP"):  # set when a job is requeued after a GPU hang (as in evaluate_bench.py)
    import torch
    torch.backends.cuda.enable_cudnn_sdp(False)

from transformers import cache_utils

for name in ("DynamicCache", "Cache"):
    cls = getattr(cache_utils, name, None)
    if cls is not None and not hasattr(cls, "get_max_length"):
        cls.get_max_length = lambda self: None

import transformers

if not hasattr(transformers, "AutoModelForVision2Seq"):  # transformers 5: lm-eval's VLM wrapper cannot import; unused
    import types
    sys.modules["lm_eval.models.hf_vlms"] = types.ModuleType("lm_eval.models.hf_vlms")

from lm_eval.__main__ import cli_evaluate

import ouro.lmeval_ouro  # noqa: F401  (registers --model ouro)

if __name__ == "__main__":
    sys.exit(cli_evaluate())
