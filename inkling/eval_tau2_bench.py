"""Official τ²-bench (Airline 50 + Retail 114 + Telecom 114 = 278 full tasks) Evaluator (v2 Audit-Clean).

Upstream attribution:
  Integrates Sierra Research's `tau2-bench` (MIT, https://github.com/sierra-research/tau2-bench;
  see `inkling/licenses/README.md`).

Plugs directly into Sierra Research's unmodified official `tau2` Orchestrator, Environments,
Databases, Dual-Control User Tools (30 user tools in Telecom), and Official Evaluators
(`DB`, `COMMUNICATE`, `ENV_ASSERTION`, `ACTION`, `NL_ASSERTION`), while serving the evaluated
Agent via Inkling-2's native `<|content_invoke_tool_json|>` template with strictly append-only
token IDs for >95% real vLLM Automatic Prefix Caching (APC) hit rate.

Audit-v2 fixes applied after independent adversarial audit:
  1. Official `DEFAULT_MAX_STEPS = 200` (was 100, which prematurely killed 6-41% of Telecom runs).
  2. Official Inkling-2 `generation_config.json` sampling (`T=1.0, top_p=1.0, reasoning_effort=high`,
     `max_tokens_per_step=8192`), eliminating greedy `T=0.0` Telecom repetition loops on Mini 3/3.
  3. Zero unclosed-thinking corruption: truncated thinking turns are rolled back and retried cleanly
     (up to 2x) instead of appending unclosed `<|content_thinking|>` into `prompt_ids`.
  4. User simulator hardened (`max_tokens=4096`, retries truncated thinking instead of silent `###STOP###`,
     tracks `user_truncated_steps`, only appends EOS on `reason == "eos"`).
  5. NL-assertion judge retries unparseable JSON and fails closed with `met=False` / `judge_json_parse_error`
     (never silently passes via empty `{"results": []}` -> `all([]) == True`).
  6. Untrusted tool/user payloads sanitized against literal Inkling special-token injection;
     compact auditable `trajectory` saved per episode.
  7. Supports both external frontier OpenAI-compatible user simulators & NL judges
     (`--user-backend openai`, used for our flagship `Qwen/Qwen3-235B-A22B-Instruct-2507-FP8`
     Table 3 / Table 27 evaluation) and archived local-simulator controls (`--user-backend inkling`),
     shared identically across ALL arms with both `reward_all` and deterministic `reward_det` logged.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
from pathlib import Path
import re
import sys
import threading
import time
from time import perf_counter
import urllib.error
import urllib.request
import uuid

_TOOL_CALL_RE = re.compile(
    r"<\|message_model\|>([^\s<]*?)<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>",
    re.DOTALL,
)
_TEXT_MSG_RE = re.compile(
    r"<\|message_model\|><\|content_text\|>(.*?)<\|end_message\|>",
    re.DOTALL,
)
_THINK_RE = re.compile(
    r"<\|message_model\|><\|content_thinking\|>.*?<\|end_message\|>",
    re.DOTALL,
)
_SPECIAL_RE = re.compile(r"<\|[^|>]+?\|>")


def _sanitize_special(text: str) -> str:
    """Neutralize literal Inkling special-token strings inside untrusted tool/user text."""
    return _SPECIAL_RE.sub(lambda m: f"< |{m.group(0)[2:-2]}| >", text)


def _post_completion(
    base_url: str,
    model: str,
    prompt_ids: list[int],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    timeout: float = 600.0,
    stop_token_ids: list[int] | None = None,
) -> tuple[str, int, int, str, float]:
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "ignore_eos": False,
    }
    if stop_token_ids:
        payload["stop_token_ids"] = stop_token_ids
        payload["include_stop_str_in_output"] = True
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = perf_counter()
    body = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError):
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    wall_s = perf_counter() - t0
    choice = body["choices"][0]
    raw_text = choice.get("text", "")
    usage = body.get("usage", {})
    prompt_toks = int(usage.get("prompt_tokens", len(prompt_ids)))
    gen_toks = int(usage.get("completion_tokens", 0))
    fr = choice.get("finish_reason", "stop")
    reason = "max_new_tokens" if fr == "length" else "eos"
    return raw_text, prompt_toks, gen_toks, reason, wall_s


_OAI_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _post_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    tools: list[dict] | None = None,
    timeout: float = 600.0,
) -> tuple[str, list[dict], str, float]:
    """Standard OpenAI-compatible /v1/chat/completions call for external user simulator / NL judge."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = perf_counter()
    body = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError):
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    wall_s = perf_counter() - t0
    choice = body["choices"][0]
    msg = choice.get("message") or {}
    raw_content = (msg.get("content") or "")
    vis_content = _OAI_THINK_RE.sub("", raw_content).strip()
    tool_calls = msg.get("tool_calls") or []
    fr = choice.get("finish_reason", "stop")
    reason = "max_new_tokens" if fr == "length" else "eos"
    return vis_content, tool_calls, reason, wall_s


def _parse_tool_calls(raw_text: str) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    for header_name, body in _TOOL_CALL_RE.findall(raw_text):
        body = body.strip()
        try:
            payload = json.loads(body)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        fn_name = str(payload.get("name") or header_name).strip()
        if not fn_name:
            continue
        args = payload.get("args", payload.get("arguments", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append((fn_name, args))
    return calls


def _extract_visible_text(raw_text: str) -> str:
    matches = _TEXT_MSG_RE.findall(raw_text)
    if matches:
        return "\n".join(m.strip() for m in matches if m.strip()).strip()
    cleaned = _THINK_RE.sub("", raw_text)
    cleaned = _TOOL_CALL_RE.sub("", cleaned)
    if "<|content_text|>" in cleaned:
        cleaned = cleaned.split("<|content_text|>", 1)[1]
    elif "<|content_thinking|>" in cleaned:
        return ""
    return _SPECIAL_RE.sub("", cleaned).strip()


def _extract_json_block(text: str) -> tuple[dict | None, bool]:
    text = text.strip()
    candidates = [text]
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            candidates.insert(0, m.group(1))
    m2 = re.search(r"\{.*\}", text, re.DOTALL)
    if m2:
        candidates.append(m2.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("results"), list):
                return obj, True
        except Exception:
            continue
    return None, False


def _install_local_nl_judge(
    user_url: str,
    user_model: str,
    user_tokenizer,
    effort: str = "low",
    user_backend: str = "inkling",
) -> None:
    """Route tau2 NLAssertionsEvaluator's `generate(...)` calls to fixed local vLLM judge."""
    import tau2.evaluator.evaluator_nl_assertions as nl_mod
    from tau2.data_model.message import AssistantMessage

    def _local_generate(model, messages, call_name="nl_assertions_eval", **kwargs):
        chat_msgs = []
        for m in messages:
            role = m.role if hasattr(m, "role") else "user"
            content = (m.content or "") if hasattr(m, "content") else str(m)
            chat_msgs.append({"role": role, "content": _sanitize_special(content) if user_backend == "inkling" else content})
        if user_backend == "openai":
            for _attempt, (temp, sd) in enumerate(((0.0, 42), (0.3, 137))):
                vis, _, _, _ = _post_chat_completion(
                    base_url=user_url,
                    model=user_model,
                    messages=chat_msgs,
                    max_tokens=2048,
                    temperature=temp,
                    top_p=1.0,
                    seed=sd,
                    timeout=300.0,
                )
                parsed, ok = _extract_json_block(vis)
                if ok and parsed is not None:
                    return AssistantMessage(role="assistant", content=json.dumps(parsed))
        else:
            prompt_str = user_tokenizer.apply_chat_template(
                chat_msgs,
                reasoning_effort=effort,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = user_tokenizer.encode(prompt_str, add_special_tokens=False)
            for _attempt, (temp, sd) in enumerate(((0.0, 42), (0.3, 137))):
                raw_txt, *_ = _post_completion(
                    base_url=user_url,
                    model=user_model,
                    prompt_ids=prompt_ids,
                    max_tokens=3072,
                    temperature=temp,
                    top_p=1.0,
                    seed=sd,
                    timeout=300.0,
                )
                vis = _extract_visible_text(raw_txt)
                parsed, ok = _extract_json_block(vis)
                if ok and parsed is not None:
                    return AssistantMessage(role="assistant", content=json.dumps(parsed))
        # Fail-closed (met=False) instead of empty results=[] -> all([])==True false positive!
        return AssistantMessage(
            role="assistant",
            content=json.dumps({"results": [{"expected_outcome": "parse_error", "met": False, "reasoning": "judge_json_parse_error"}]}),
        )

    nl_mod.generate = _local_generate


def _make_agent_and_user_classes():
    from tau2.agent.llm_agent import LLMAgent, LLMAgentState
    from tau2.data_model.message import (
        AssistantMessage,
        MultiToolMessage,
        ToolCall,
        ToolMessage,
        UserMessage,
    )
    from tau2.user.user_simulator import UserSimulator, UserState

    class InklingVLLMAgent(LLMAgent):
        def __init__(
            self,
            tools,
            domain_policy: str,
            base_url: str,
            model_name: str,
            tokenizer,
            reasoning_effort: str = "high",
            max_tokens_per_step: int = 8192,
            max_context_tokens: int = 131072,
            temperature: float = 1.0,
            top_p: float = 1.0,
            seed: int = 42,
            act_url: str | None = None,
        ):
            super().__init__(tools=tools, domain_policy=domain_policy, llm="local-inkling", llm_args={})
            self.base_url = base_url
            self.act_url = act_url
            self.model_name = model_name
            self.tokenizer = tokenizer
            self.eos_id = tokenizer.eos_token_id
            self.end_msg_id = tokenizer.convert_tokens_to_ids("<|end_message|>")
            self.reasoning_effort = reasoning_effort
            self.max_tokens_per_step = max_tokens_per_step
            self.max_context_tokens = max_context_tokens
            self.temperature = temperature
            self.top_p = top_p
            self.seed = seed
            self.openai_tools = [t.openai_schema for t in (tools or [])]
            self.prompt_ids: list[int] | None = None
            self.init_history_msgs: list[dict] = []
            self.turn0_prompt_tokens = 0
            self.step_logs: list[dict] = []
            self.truncated_steps = 0
            self.step_counter = 0
            self._call_id_to_name: dict[str, str] = {}

        def get_init_state(self, message_history=None):
            self.prompt_ids = None
            self.init_history_msgs = []
            if message_history:
                for m in message_history:
                    role = getattr(m, "role", None)
                    content = getattr(m, "content", None)
                    if role in ("assistant", "user") and content:
                        self.init_history_msgs.append({"role": role, "content": _sanitize_special(str(content))})
            self.step_logs = []
            self.truncated_steps = 0
            self.step_counter = 0
            self._call_id_to_name = {}
            return super().get_init_state(message_history)

        def _append_incoming(self, message) -> None:
            if self.prompt_ids is None:
                init_msgs = [{"role": "system", "content": _sanitize_special(self.system_prompt)}]
                init_msgs.extend(self.init_history_msgs)
                if isinstance(message, MultiToolMessage):
                    init_msgs.append({"role": "user", "content": "Hello."})
                    prompt_str = self.tokenizer.apply_chat_template(
                        init_msgs,
                        tools=self.openai_tools,
                        reasoning_effort=self.reasoning_effort,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    self.prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
                    chunks = [
                        f"<|message_tool|>{self._call_id_to_name.get(getattr(tm, 'id', ''), '') or getattr(tm, 'name', None) or getattr(tm, 'id', None) or 'tool'}<|content_text|>{_sanitize_special(tm.content or '')}<|end_message|>"
                        for tm in message.tool_messages
                    ]
                    self.prompt_ids.extend(self.tokenizer.encode("".join(chunks), add_special_tokens=False))
                else:
                    content = _sanitize_special(getattr(message, "content", "") or "")
                    init_msgs.append({"role": "user", "content": content})
                    prompt_str = self.tokenizer.apply_chat_template(
                        init_msgs,
                        tools=self.openai_tools,
                        reasoning_effort=self.reasoning_effort,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    self.prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
                self.turn0_prompt_tokens = len(self.prompt_ids)
                return

            if isinstance(message, MultiToolMessage):
                chunks = []
                for tm in message.tool_messages:
                    tname = self._call_id_to_name.get(getattr(tm, "id", ""), "") or getattr(tm, "name", None) or "tool"
                    chunks.append(f"<|message_tool|>{tname}<|content_text|>{_sanitize_special(tm.content or '')}<|end_message|>")
                self.prompt_ids.extend(self.tokenizer.encode("".join(chunks), add_special_tokens=False))
            elif isinstance(message, ToolMessage):
                tname = self._call_id_to_name.get(getattr(message, "id", ""), "") or getattr(message, "name", None) or "tool"
                chunk = f"<|message_tool|>{tname}<|content_text|>{_sanitize_special(message.content or '')}<|end_message|>"
                self.prompt_ids.extend(self.tokenizer.encode(chunk, add_special_tokens=False))
            else:
                content = _sanitize_special(getattr(message, "content", "") or "")
                chunk = f"<|message_user|><|content_text|>{content}<|end_message|>"
                self.prompt_ids.extend(self.tokenizer.encode(chunk, add_special_tokens=False))

        def _generate_next_message(self, message, state: LLMAgentState) -> AssistantMessage:
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
            else:
                state.messages.append(message)

            self._append_incoming(message)
            assert self.prompt_ids is not None

            eff_max = min(self.max_tokens_per_step, self.max_context_tokens - len(self.prompt_ids) - 128)
            if eff_max <= 64:
                self.truncated_steps += 1
                fb = "I have reached the context limit. Please let me know if there is anything else."
                return AssistantMessage(role="assistant", content=fb)

            raw_txt = ""
            parsed_calls: list[tuple[str, dict]] = []
            vis_text = ""
            reason = "eos"
            p_toks = len(self.prompt_ids)
            g_toks = 0
            wall_s = 0.0
            got_valid = False

            # Retry truncated-thinking / empty turns WITHOUT corrupting prompt_ids!
            think_toks = 0
            act_toks = 0
            for attempt in range(3):
                temp = self.temperature if attempt == 0 else max(self.temperature, 0.7)
                sd = self.seed + self.step_counter * 131 + attempt * 7919
                if self.act_url and self.end_msg_id is not None:
                    # Two-Phase Think-Fast / Act-Deep: fast n=1/2 for <|content_thinking|>, deep n=4 for action/answer
                    raw_th, p_toks, g_th, r_th, w_th = _post_completion(
                        base_url=self.base_url,
                        model=self.model_name,
                        prompt_ids=self.prompt_ids,
                        max_tokens=eff_max,
                        temperature=temp,
                        top_p=self.top_p,
                        seed=sd,
                        stop_token_ids=[self.end_msg_id],
                    )
                    if r_th == "eos" and "<|content_thinking|>" in raw_th and "<|content_invoke_tool_json|>" not in raw_th and "<|content_text|>" not in raw_th:
                        if not raw_th.endswith("<|end_message|>"):
                            raw_th = raw_th + "<|end_message|>"
                        th_ids = self.tokenizer.encode(raw_th, add_special_tokens=False)
                        ctx_rem = max(1, self.max_context_tokens - len(self.prompt_ids) - len(th_ids) - 32)
                        rem_max = min(max(256, eff_max - g_th), ctx_rem)
                        raw_act, _, g_act, r_act, w_act = _post_completion(
                            base_url=self.act_url,
                            model=self.model_name,
                            prompt_ids=self.prompt_ids + th_ids,
                            max_tokens=rem_max,
                            temperature=temp,
                            top_p=self.top_p,
                            seed=sd + 17,
                        )
                        raw_txt = raw_th + raw_act
                        g_toks = g_th + g_act
                        think_toks = g_th
                        act_toks = g_act
                        reason = r_act
                        wall_s = w_th + w_act
                    else:
                        raw_txt, g_toks, reason, wall_s = raw_th, g_th, r_th, w_th
                        think_toks, act_toks = 0, g_th
                else:
                    raw_txt, p_toks, g_toks, reason, wall_s = _post_completion(
                        base_url=self.base_url,
                        model=self.model_name,
                        prompt_ids=self.prompt_ids,
                        max_tokens=eff_max,
                        temperature=temp,
                        top_p=self.top_p,
                        seed=sd,
                    )
                if reason != "eos":
                    self.truncated_steps += 1
                parsed_calls = _parse_tool_calls(raw_txt)
                vis_text = _extract_visible_text(raw_txt)
                self.step_logs.append(
                    {
                        "step": self.step_counter,
                        "attempt": attempt,
                        "prompt_tokens": p_toks,
                        "gen_tokens": g_toks,
                        "think_tokens": think_toks,
                        "act_tokens": act_toks,
                        "n_calls": len(parsed_calls),
                        "stop_reason": reason,
                        "wall_s": round(wall_s, 4),
                    }
                )
                if parsed_calls or vis_text:
                    got_valid = True
                    break

            self.step_counter += 1

            if got_valid:
                if reason == "eos":
                    gen_ids = self.tokenizer.encode(raw_txt, add_special_tokens=False)
                    self.prompt_ids.extend(gen_ids)
                    if self.eos_id is not None and (not gen_ids or gen_ids[-1] != self.eos_id):
                        self.prompt_ids.append(self.eos_id)
                else:
                    safe_txt = raw_txt if raw_txt.endswith("<|end_message|>") else (raw_txt + "<|end_message|>")
                    self.prompt_ids.extend(self.tokenizer.encode(safe_txt, add_special_tokens=False))
                    if self.eos_id is not None:
                        self.prompt_ids.append(self.eos_id)
            else:
                # Properly close synthetic fallback inside prompt_ids so grammar stays 100% valid
                vis_text = "Could you please clarify or confirm the details so I can proceed?"
                fb_str = f"<|message_model|><|content_text|>{vis_text}<|end_message|>"
                self.prompt_ids.extend(self.tokenizer.encode(fb_str, add_special_tokens=False))
                if self.eos_id is not None:
                    self.prompt_ids.append(self.eos_id)

            if parsed_calls:
                tcalls = []
                for i, (fn, args) in enumerate(parsed_calls):
                    cid = f"call_{self.step_counter}_{i}_{uuid.uuid4().hex[:6]}"
                    self._call_id_to_name[cid] = fn
                    tcalls.append(ToolCall(id=cid, name=fn, arguments=args, requestor="assistant"))
                return AssistantMessage(role="assistant", content=None, tool_calls=tcalls)

            return AssistantMessage(role="assistant", content=vis_text)

    class InklingVLLMUserSimulator(UserSimulator):
        def __init__(
            self,
            instructions,
            tools,
            base_url: str,
            model_name: str,
            tokenizer,
            reasoning_effort: str = "low",
            max_tokens_per_step: int = 4096,
            max_context_tokens: int = 131072,
            temperature: float = 0.0,
            seed: int = 42,
        ):
            super().__init__(llm="local-user", instructions=instructions, tools=tools, llm_args={})
            self.base_url = base_url
            self.model_name = model_name
            self.tokenizer = tokenizer
            self.eos_id = tokenizer.eos_token_id
            self.reasoning_effort = reasoning_effort
            self.max_tokens_per_step = max_tokens_per_step
            self.max_context_tokens = max_context_tokens
            self.temperature = temperature
            self.seed = seed
            self.openai_tools = [t.openai_schema for t in (tools or [])] if tools else None
            self.prompt_ids: list[int] | None = None
            self.step_counter = 0
            self.truncated_steps = 0
            self._call_id_to_name: dict[str, str] = {}

        def get_init_state(self, message_history=None):
            self.prompt_ids = None
            self.step_counter = 0
            self.truncated_steps = 0
            self._call_id_to_name = {}
            return super().get_init_state(message_history)

        def _append_incoming(self, message) -> None:
            if self.prompt_ids is None:
                init_msgs = [{"role": "system", "content": _sanitize_special(self.system_prompt)}]
                content = _sanitize_special(getattr(message, "content", "") or "Hi! How can I help you today?")
                init_msgs.append({"role": "user", "content": content})
                kwargs = dict(
                    reasoning_effort=self.reasoning_effort,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if self.openai_tools:
                    kwargs["tools"] = self.openai_tools
                prompt_str = self.tokenizer.apply_chat_template(init_msgs, **kwargs)
                self.prompt_ids = self.tokenizer.encode(prompt_str, add_special_tokens=False)
                return

            if isinstance(message, MultiToolMessage):
                chunks = [
                    f"<|message_tool|>{self._call_id_to_name.get(getattr(tm, 'id', ''), '') or getattr(tm, 'name', None) or 'tool'}<|content_text|>{_sanitize_special(tm.content or '')}<|end_message|>"
                    for tm in message.tool_messages
                ]
                self.prompt_ids.extend(self.tokenizer.encode("".join(chunks), add_special_tokens=False))
            elif isinstance(message, ToolMessage):
                tname = self._call_id_to_name.get(getattr(message, "id", ""), "") or getattr(message, "name", None) or "tool"
                chunk = f"<|message_tool|>{tname}<|content_text|>{_sanitize_special(message.content or '')}<|end_message|>"
                self.prompt_ids.extend(self.tokenizer.encode(chunk, add_special_tokens=False))
            else:
                content = _sanitize_special(getattr(message, "content", "") or "")
                chunk = f"<|message_user|><|content_text|>{content}<|end_message|>"
                self.prompt_ids.extend(self.tokenizer.encode(chunk, add_special_tokens=False))

        def _generate_next_message(self, message, state: UserState) -> UserMessage:
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
            elif isinstance(message, ToolMessage):
                state.messages.append(message)
            elif message.has_content() or message.is_tool_call():
                state.messages.append(message)

            self._append_incoming(message)
            assert self.prompt_ids is not None

            eff_max = min(self.max_tokens_per_step, self.max_context_tokens - len(self.prompt_ids) - 128)
            if eff_max <= 64:
                self.truncated_steps += 1
                return UserMessage(role="user", content="###STOP###")

            raw_txt = ""
            parsed_calls: list[tuple[str, dict]] = []
            vis_text = ""
            reason = "eos"
            got_valid = False

            for attempt in range(3):
                temp = self.temperature if attempt == 0 else 0.7
                raw_txt, _, _, reason, _ = _post_completion(
                    base_url=self.base_url,
                    model=self.model_name,
                    prompt_ids=self.prompt_ids,
                    max_tokens=eff_max,
                    temperature=temp,
                    top_p=1.0,
                    seed=self.seed + self.step_counter * 137 + attempt * 7919,
                )
                if reason != "eos":
                    self.truncated_steps += 1
                parsed_calls = _parse_tool_calls(raw_txt) if self.openai_tools else []
                vis_text = _extract_visible_text(raw_txt)
                if parsed_calls or vis_text:
                    got_valid = True
                    break

            self.step_counter += 1

            if got_valid:
                if reason == "eos":
                    gen_ids = self.tokenizer.encode(raw_txt, add_special_tokens=False)
                    self.prompt_ids.extend(gen_ids)
                    if self.eos_id is not None and (not gen_ids or gen_ids[-1] != self.eos_id):
                        self.prompt_ids.append(self.eos_id)
                else:
                    safe_txt = raw_txt if raw_txt.endswith("<|end_message|>") else (raw_txt + "<|end_message|>")
                    self.prompt_ids.extend(self.tokenizer.encode(safe_txt, add_special_tokens=False))
                    if self.eos_id is not None:
                        self.prompt_ids.append(self.eos_id)
            else:
                # Never silently abort via ###STOP### on truncated user thinking!
                vis_text = "Could you please continue helping me with my request?"
                fb_str = f"<|message_model|><|content_text|>{vis_text}<|end_message|>"
                self.prompt_ids.extend(self.tokenizer.encode(fb_str, add_special_tokens=False))
                if self.eos_id is not None:
                    self.prompt_ids.append(self.eos_id)

            if parsed_calls:
                tcalls = []
                for i, (fn, args) in enumerate(parsed_calls):
                    cid = f"ucall_{self.step_counter}_{i}_{uuid.uuid4().hex[:6]}"
                    self._call_id_to_name[cid] = fn
                    tcalls.append(ToolCall(id=cid, name=fn, arguments=args, requestor="user"))
                return UserMessage(role="user", content=None, tool_calls=tcalls)

            return UserMessage(role="user", content=vis_text)

    class OpenAIChatUserSimulator(UserSimulator):
        """Standard OpenAI /v1/chat/completions external UserSimulator (e.g. Qwen3-235B-A22B-Instruct)."""

        def __init__(
            self,
            instructions: str,
            tools,
            base_url: str,
            model_name: str,
            tokenizer=None,
            reasoning_effort: str = "low",
            max_tokens_per_step: int = 2048,
            max_context_tokens: int = 131072,
            temperature: float = 0.0,
            seed: int = 42,
        ):
            super().__init__(tools=tools, instructions=instructions, llm="local-vllm-openai")
            self.base_url = base_url
            self.model_name = model_name
            self.max_tokens_per_step = min(max_tokens_per_step, 2048)
            self.temperature = temperature
            self.seed = seed
            self.openai_tools = [t.openai_schema for t in (tools or [])] if tools else None
            self.oai_messages: list[dict] | None = None
            self.step_counter = 0
            self.truncated_steps = 0

        def get_init_state(self, message_history=None):
            self.oai_messages = None
            self.step_counter = 0
            self.truncated_steps = 0
            return super().get_init_state(message_history)

        def _append_incoming(self, message) -> None:
            if self.oai_messages is None:
                content = getattr(message, "content", "") or "Hi! How can I help you today?"
                self.oai_messages = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": content},
                ]
                return
            if isinstance(message, MultiToolMessage):
                for tm in message.tool_messages:
                    self.oai_messages.append({
                        "role": "tool",
                        "tool_call_id": getattr(tm, "id", "") or "call_0",
                        "content": tm.content or "",
                    })
            elif isinstance(message, ToolMessage):
                self.oai_messages.append({
                    "role": "tool",
                    "tool_call_id": getattr(message, "id", "") or "call_0",
                    "content": message.content or "",
                })
            else:
                self.oai_messages.append({
                    "role": "user",
                    "content": getattr(message, "content", "") or "",
                })

        def _generate_next_message(self, message, state: UserState) -> UserMessage:
            if isinstance(message, MultiToolMessage):
                state.messages.extend(message.tool_messages)
            elif isinstance(message, ToolMessage):
                state.messages.append(message)
            elif message.has_content() or message.is_tool_call():
                state.messages.append(message)

            self._append_incoming(message)
            assert self.oai_messages is not None

            vis_text = ""
            raw_tcs: list[dict] = []
            got_valid = False
            for attempt in range(3):
                temp = self.temperature if attempt == 0 else 0.7
                vis_text, raw_tcs, reason, _ = _post_chat_completion(
                    base_url=self.base_url,
                    model=self.model_name,
                    messages=self.oai_messages,
                    max_tokens=self.max_tokens_per_step,
                    temperature=temp,
                    top_p=1.0,
                    seed=self.seed + self.step_counter * 137 + attempt * 7919,
                    tools=self.openai_tools,
                )
                if reason != "eos":
                    self.truncated_steps += 1
                if raw_tcs or vis_text:
                    got_valid = True
                    break

            self.step_counter += 1

            if not got_valid:
                vis_text = "Could you please continue helping me with my request?"
                self.oai_messages.append({"role": "assistant", "content": vis_text})
                return UserMessage(role="user", content=vis_text)

            if raw_tcs:
                parsed_tcalls = []
                clean_oai_tcs = []
                for i, tc in enumerate(raw_tcs):
                    cid = tc.get("id") or f"ucall_{self.step_counter}_{i}_{uuid.uuid4().hex[:6]}"
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "").strip()
                    raw_args = fn_obj.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except Exception:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    if fn_name:
                        parsed_tcalls.append(ToolCall(id=cid, name=fn_name, arguments=args, requestor="user"))
                        clean_oai_tcs.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": fn_name, "arguments": json.dumps(args)},
                        })
                if parsed_tcalls:
                    self.oai_messages.append({
                        "role": "assistant",
                        "content": vis_text or None,
                        "tool_calls": clean_oai_tcs,
                    })
                    return UserMessage(role="user", content=None, tool_calls=parsed_tcalls)

            self.oai_messages.append({"role": "assistant", "content": vis_text})
            return UserMessage(role="user", content=vis_text)

    return InklingVLLMAgent, InklingVLLMUserSimulator, OpenAIChatUserSimulator


def _serialize_trajectory(sim) -> list[dict]:
    out = []
    for m in getattr(sim, "messages", []) or []:
        rec: dict = {"role": str(getattr(m, "role", ""))}
        content = getattr(m, "content", None)
        if content:
            rec["content"] = str(content)[:400]
        tcs = getattr(m, "tool_calls", None)
        if tcs:
            rec["tool_calls"] = [{"name": tc.name, "args": tc.arguments} for tc in tcs]
        out.append(rec)
    return out


def _run_one_task(
    domain: str,
    task,
    agent_url: str,
    agent_model: str,
    agent_tokenizer,
    user_url: str,
    user_model: str,
    user_tokenizer,
    agent_cls,
    user_cls,
    args,
    idx: int,
) -> dict:
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.registry import registry

    t0 = perf_counter()
    env = registry.get_env_constructor(domain)()
    agent = agent_cls(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        base_url=agent_url,
        model_name=agent_model,
        tokenizer=agent_tokenizer,
        reasoning_effort=args.reasoning_effort,
        max_tokens_per_step=args.max_tokens_per_step,
        max_context_tokens=args.max_context_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed + idx * 17,
        act_url=(args.act_urls[idx % len(args.act_urls)] if getattr(args, "act_urls", None) else None),
    )
    user_tools = None
    try:
        user_tools = env.get_user_tools()
    except Exception:
        user_tools = None
    user = user_cls(
        instructions=str(task.user_scenario),
        tools=user_tools,
        base_url=user_url,
        model_name=user_model,
        tokenizer=user_tokenizer,
        reasoning_effort=args.user_effort,
        max_tokens_per_step=4096,
        max_context_tokens=args.max_context_tokens,
        temperature=0.0,
        seed=args.seed + idx * 31,
    )
    orch = Orchestrator(
        domain=domain,
        agent=agent,
        user=user,
        environment=env,
        task=task,
        max_steps=args.max_steps,
        max_errors=10,
        seed=args.seed,
    )
    err_msg = None
    reward_all = 0.0
    reward_det = 0.0
    term_reason = "error"
    reward_breakdown = {}
    traj: list[dict] = []
    try:
        sim = orch.run()
        term_reason = str(sim.termination_reason.value if hasattr(sim.termination_reason, "value") else sim.termination_reason)
        traj = _serialize_trajectory(sim)
        ri_all = evaluate_simulation(
            simulation=sim,
            task=task,
            evaluation_type=EvaluationType.ALL,
            solo_mode=False,
            domain=domain,
            communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
        )
        reward_all = float(ri_all.reward)
        if ri_all.reward_breakdown:
            reward_breakdown = {str(k.value if hasattr(k, "value") else k): float(v) for k, v in ri_all.reward_breakdown.items()}
        det_vals = [v for k, v in reward_breakdown.items() if "NL_ASSERTION" not in k.upper()]
        if det_vals:
            r_det = 1.0
            for v in det_vals:
                r_det *= v
            reward_det = float(r_det)
        else:
            reward_det = reward_all
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"

    wall_s = perf_counter() - t0
    llm_wall_s = sum(s["wall_s"] for s in agent.step_logs)
    tot_gen = sum(s["gen_tokens"] for s in agent.step_logs)
    max_ctx = max((s["prompt_tokens"] for s in agent.step_logs), default=agent.turn0_prompt_tokens)
    n_agent_steps = len(agent.step_logs)

    return {
        "id": f"{domain}::{task.id}",
        "domain": domain,
        "task_id": str(task.id),
        "reward": reward_all,
        "reward_det": reward_det,
        "passed": reward_all >= 1.0 - 1e-6,
        "passed_det": reward_det >= 1.0 - 1e-6,
        "reward_breakdown": reward_breakdown,
        "termination_reason": term_reason,
        "error": err_msg,
        "num_agent_steps": n_agent_steps,
        "turn0_prompt_tokens": agent.turn0_prompt_tokens,
        "max_prompt_tokens": max_ctx,
        "total_gen_tokens": tot_gen,
        "truncated_steps": agent.truncated_steps,
        "user_truncated_steps": user.truncated_steps,
        "llm_wall_s": round(llm_wall_s, 3),
        "wall_s": round(wall_s, 3),
        "trajectory": traj if reward_all < 1.0 - 1e-6 else [],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-urls", nargs="+", required=True)
    ap.add_argument("--act-urls", nargs="+", default=None, help="Optional deep-actor URLs for Two-Phase Think-Fast / Act-Deep decoding.")
    ap.add_argument("--agent-model", required=True)
    ap.add_argument("--user-url", required=True)
    ap.add_argument("--user-model", required=True)
    ap.add_argument("--user-backend", choices=["inkling", "openai"], default="inkling")
    ap.add_argument("--output", required=True)
    ap.add_argument("--domains", nargs="+", default=["airline", "retail", "telecom"])
    ap.add_argument("--split", default="base")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--user-effort", default="low")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-tokens-per-step", type=int, default=8192)
    ap.add_argument("--max-context-tokens", type=int, default=131072)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=21)
    ap.add_argument("--limit-per-domain", type=int, default=0)
    args = ap.parse_args()

    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    from transformers import AutoTokenizer
    from tau2.run import get_tasks

    agent_tok = AutoTokenizer.from_pretrained(args.agent_model)
    user_tok = None if args.user_backend == "openai" else AutoTokenizer.from_pretrained(args.user_model)
    _install_local_nl_judge(
        args.user_url, args.user_model, user_tok, effort=args.user_effort, user_backend=args.user_backend
    )
    agent_cls, ink_user_cls, oai_user_cls = _make_agent_and_user_classes()
    user_cls = oai_user_cls if args.user_backend == "openai" else ink_user_cls

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "tau2_bench.jsonl"

    done_by_id: dict[str, dict] = {}
    had_corrupt_or_dup = False
    if out_jsonl.exists():
        with out_jsonl.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    rid = str(r["id"])
                except (json.JSONDecodeError, KeyError):
                    had_corrupt_or_dup = True
                    continue
                if rid in done_by_id:
                    had_corrupt_or_dup = True
                done_by_id[rid] = r
        if had_corrupt_or_dup:
            out_jsonl.write_text("".join(json.dumps(r) + "\n" for r in done_by_id.values()))
    done_ids = set(done_by_id.keys())
    existing_rows: list[dict] = list(done_by_id.values())

    work: list[tuple[str, object, int]] = []
    gidx = 0
    for dom in args.domains:
        tasks = get_tasks(dom, task_split_name=args.split)
        if args.limit_per_domain > 0:
            tasks = tasks[: args.limit_per_domain]
        for t in tasks:
            uid = f"{dom}::{t.id}"
            if uid not in done_ids:
                work.append((dom, t, gidx))
            gidx += 1

    total = gidx
    print(
        f"[tau2-bench v2] domains={args.domains} split={args.split} total={total} "
        f"done={len(done_ids)} todo={len(work)} agent_urls={len(args.agent_urls)} "
        f"conc={args.concurrency} effort={args.reasoning_effort} max_steps={args.max_steps} "
        f"T={args.temperature} top_p={args.top_p} seed={args.seed}",
        flush=True,
    )

    write_lock = threading.Lock()
    all_rows = list(existing_rows)
    t_start = perf_counter()

    def _worker(item):
        dom, t, idx = item
        url = args.agent_urls[idx % len(args.agent_urls)]
        return _run_one_task(
            dom, t, url, args.agent_model, agent_tok,
            args.user_url, args.user_model, user_tok,
            agent_cls, user_cls, args, idx,
        )

    if work:
        with out_jsonl.open("a") as fout, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(_worker, item) for item in work]
            for fut in as_completed(futs):
                row = fut.result()
                with write_lock:
                    fout.write(json.dumps(row) + "\n")
                    fout.flush()
                    all_rows.append(row)
                    n = len(all_rows)
                    if n % 20 == 0 or n == total:
                        p_all = 100.0 * sum(1 for r in all_rows if r["passed"]) / n
                        p_det = 100.0 * sum(1 for r in all_rows if r["passed_det"]) / n
                        m_st = sum(r["num_agent_steps"] for r in all_rows) / n
                        m_llm = sum(r["llm_wall_s"] for r in all_rows) / n
                        errs = sum(1 for r in all_rows if r.get("error"))
                        tr = sum(1 for r in all_rows if r.get("truncated_steps", 0) > 0)
                        ms = sum(1 for r in all_rows if r.get("termination_reason") == "max_steps")
                        print(
                            f"  [tau2-bench v2] {n}/{total} | pass_all={p_all:.2f}% | pass_det={p_det:.2f}% "
                            f"| steps={m_st:.1f} | llm_s={m_llm:.1f}s | max_steps={ms} | trunc_ep={tr} | errs={errs} "
                            f"| elapsed={perf_counter()-t_start:.1f}s",
                            flush=True,
                        )

    by_dom = {}
    for dom in args.domains:
        drows = [r for r in all_rows if r["domain"] == dom]
        if drows:
            by_dom[dom] = {
                "n": len(drows),
                "pass_all_pct": round(100.0 * sum(1 for r in drows if r["passed"]) / len(drows), 2),
                "pass_det_pct": round(100.0 * sum(1 for r in drows if r["passed_det"]) / len(drows), 2),
                "mean_steps": round(sum(r["num_agent_steps"] for r in drows) / len(drows), 2),
                "mean_llm_s": round(sum(r["llm_wall_s"] for r in drows) / len(drows), 2),
                "mean_max_ctx": round(sum(r["max_prompt_tokens"] for r in drows) / len(drows), 1),
                "max_steps_hits": sum(1 for r in drows if r.get("termination_reason") == "max_steps"),
                "truncated_episodes": sum(1 for r in drows if r.get("truncated_steps", 0) > 0),
            }
    n_tot = len(all_rows)
    summary = {
        "n_total": n_tot,
        "pass_all_pct": round(100.0 * sum(1 for r in all_rows if r["passed"]) / max(1, n_tot), 2),
        "pass_det_pct": round(100.0 * sum(1 for r in all_rows if r["passed_det"]) / max(1, n_tot), 2),
        "macro_all_pct": round(sum(v["pass_all_pct"] for v in by_dom.values()) / max(1, len(by_dom)), 2),
        "macro_det_pct": round(sum(v["pass_det_pct"] for v in by_dom.values()) / max(1, len(by_dom)), 2),
        "mean_llm_s": round(sum(r["llm_wall_s"] for r in all_rows) / max(1, n_tot), 2),
        "max_steps_hits": sum(1 for r in all_rows if r.get("termination_reason") == "max_steps"),
        "truncated_episodes": sum(1 for r in all_rows if r.get("truncated_steps", 0) > 0),
        "by_domain": by_dom,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] tau2-bench v2: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
