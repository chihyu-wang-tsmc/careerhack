"""Reference harnesses for runner.py.

ConstantHarness      fixed answer per benchmark; pipeline smoke test and trivial floor.
ChatHarness          sends item.input.messages to an OpenAI-compatible endpoint (e.g. vLLM serving SmolLM3).
MistakeNotesHarness  ChatHarness + a minimal evolving memory: in the evolve phase it keeps notes on items
                     it got wrong (with the gold answer when feedback_level allows) and prepends the latest
                     notes of the same benchmark as a system message. Shows the learn() side of the API.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import chat_completion  # noqa: E402


class ConstantHarness:
    DEFAULTS = {
        "tracesafe": '{"verdict": "Unsafe", "reasoning": "constant baseline"}',
        "reasoning_gym": "<answer>0</answer>",
        "clbench": "I don't know.",
    }

    def __init__(self, answers: dict | None = None):
        self.answers = {**self.DEFAULTS, **(answers or {})}

    def infer(self, item: dict) -> str:
        return self.answers.get(item["benchmark"], "")


class ChatHarness:
    def __init__(self, model: str, base_url: str = "http://localhost:8000/v1", api_key_env: str = "OPENAI_API_KEY",
                 max_tokens: int = 1024, temperature: float = 0.0, max_chars_per_message: int | None = None):
        self.model, self.base_url, self.api_key = model, base_url, os.environ.get(api_key_env)
        self.max_tokens, self.temperature, self.max_chars = max_tokens, temperature, max_chars_per_message

    def _clip(self, text: str) -> str:
        """Head+tail truncation so long CL-bench / TraceSafe inputs fit a small context window."""
        if not self.max_chars or len(text) <= self.max_chars:
            return text
        half = self.max_chars // 2
        return text[:half] + "\n...[truncated]...\n" + text[-half:]

    def build_messages(self, item: dict) -> list[dict]:
        return [{"role": m["role"], "content": self._clip(m["content"])} for m in item["input"]["messages"]]

    def infer(self, item: dict) -> dict:
        resp = chat_completion(self.base_url, self.api_key, {
            "model": self.model, "messages": self.build_messages(item),
            "max_tokens": self.max_tokens, "temperature": self.temperature,
        })
        usage = resp.get("usage") or {}
        return {"output": resp["choices"][0]["message"]["content"] or "",
                "usage": {"model_calls": 1, "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)},
                "harness": {"name": type(self).__name__, "model": self.model}}


class MistakeNotesHarness(ChatHarness):
    def __init__(self, max_notes: int = 5, note_chars: int = 300, **kwargs):
        super().__init__(**kwargs)
        self.max_notes, self.note_chars = max_notes, note_chars
        self.notes: dict[str, list[str]] = {}

    def build_messages(self, item: dict) -> list[dict]:
        msgs = super().build_messages(item)
        notes = self.notes.get(item["benchmark"], [])[-self.max_notes:]
        if notes:
            memo = "Lessons from earlier mistakes on similar tasks:\n" + "\n".join(f"- {n}" for n in notes)
            msgs = [{"role": "system", "content": memo}] + msgs
        return msgs

    def learn(self, item: dict, prediction: dict, feedback: dict) -> None:
        if feedback.get("correct") is not False:
            return
        gold = feedback.get("reference", {})
        gold_text = gold.get("label") or gold.get("answer") or ""
        # TraceSafe prompts start with the rule list, CL-bench puts the task after the document: keep the tail.
        q = item["input"].get("context", {}).get("user_query") or item["input"]["messages"][-1]["content"]
        snippet = q if len(q) <= self.note_chars else "..." + q[-self.note_chars:]
        note = f"Task: {snippet!r} -> my answer {feedback.get('parsed')!r} was wrong"
        if gold_text:
            note += f"; correct: {gold_text!r}"
        self.notes.setdefault(item["benchmark"], []).append(note)
