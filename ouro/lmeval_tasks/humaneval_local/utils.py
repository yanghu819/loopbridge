# Adapted from EleutherAI's lm-evaluation-harness (MIT License).
import evaluate as hf_evaluate

_COMPUTE = None


def _get_code_eval():
    global _COMPUTE
    if _COMPUTE is None:
        _COMPUTE = hf_evaluate.load("code_eval")
    return _COMPUTE


def pass_at_k(references: list[str], predictions: list[list[str]], k: list[int] = None):
    assert k is not None
    if isinstance(k, int):
        k = [k]
    res = _get_code_eval().compute(
        references=references,
        predictions=predictions,
        k=k,
    )
    return res[0]


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[doc["prompt"] + r for r in resp] for resp, doc in zip(resps, docs)]


def build_predictions_instruct(
    resps: list[list[str]], docs: list[dict]
) -> list[list[str]]:
    return [
        [
            doc["prompt"] + (r if r.rfind("```") == -1 else r[: r.rfind("```")])
            for r in resp
        ]
        for resp, doc in zip(resps, docs)
    ]
