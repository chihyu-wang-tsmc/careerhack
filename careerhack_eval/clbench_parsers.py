"""CL-bench parsers: what is fed to the model under test, and what is fed to the judge.

ModelParser (model under test)
    to_messages(item)       item.input.messages only -- rubrics/reference never reach the model.
                            Optional character budget: the longest messages are cut in the middle, which keeps
                            the start of the document and the end of the message (CL-bench puts the task after
                            the context, often in the same user message).
    parse_output(text)      final answer: <think>...</think> removed (CL-bench grades only the final solution).

JudgeParser (rubric judge)
    to_messages(item, out)  official CL-bench grading prompt (Tencent-Hunyuan/CL-bench eval.py, Apache-2.0,
                            Copyright (C) 2026 Tencent) filled with the item's rubrics and the model's final answer.
    parse_output(text)      {"score": 0|1, "requirement_status": [...], "rationale": str}, or None if unparseable.

Batch CLI -- every step reads and writes JSONL. Request files are either "plain" ({"id", "messages", ...}) or
"openai-batch" ({"custom_id", "method", "url", "body"}), which both the OpenAI Batch API and vLLM's run_batch accept.
Response files may be OpenAI/vLLM batch output or plain {"id", "output"} lines (e.g. runner.py predictions).

    1. model-requests   items -> requests for the model under test
    2. model-responses  model responses -> predictions.jsonl  {"id", "output", "raw"}
    3. judge-requests   items WITH reference (test.jsonl) + predictions -> requests for the judge
    4. judge-responses  judge responses -> graded.jsonl (shape of the official *_graded.jsonl)
       then: score.py --items test.jsonl --predictions predictions.jsonl --clbench-graded graded.jsonl

Items can be careerhack-eval/1.0 files (evolve.jsonl / test.jsonl / test.public.jsonl) or the raw CL-bench.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl  # noqa: E402

DEFAULT_JUDGE_MODEL = "gpt-5.1"
DEFAULT_REASONING_EFFORT = "low"
CHAT_URL = "/v1/chat/completions"

# Reproduced from Tencent-Hunyuan/CL-bench eval.py (Apache-2.0, Copyright (C) 2026 Tencent).
JUDGE_PROMPT = (
    "You are an impartial evaluator. Assess the candidate response against the supplied 【Rubrics】.\n\n"
    "Grading Criteria\n"
    "This is a strict, all-or-nothing grading system. The final score is binary.\n"
    "To receive a score of 1, the student's answer must perfectly satisfy every single requirement listed in the 【Rubrics】.\n"
    "If even one requirement is not fully met, the final score will be 0.\n"
    "Grading Process\n"
    "Please strictly follow the steps below for analysis—no steps may be skipped:\n"
    "Step 1: Analyze the Standard Answer\n"
    "List all explicit requirements in the 【Rubrics】 item by item (including format, content, quantity, order, etc.).\n"
    "Identify implicit requirements in the 【Rubrics】 (e.g., language style, logical structure).\n"
    "Define specific evaluation criteria for each requirement (e.g., \"must include X,\" \"must not exceed Y\").\n"
    "Step 2: Check Each Requirement Against the Student's Answer\n"
    "For every requirement in the 【Rubrics】, verify one by one whether the student's answer fully satisfies it.\n"
    "Step 3: Self-Reflection\n"
    "Before giving the final score, you must conduct the following checks:\n"
    "  Completeness Check: Whether all requirements in the standard answer have been reviewed with no omissions.\n"
    "  Strictness Check: Whether the evaluation strictly adheres to the \"fully satisfied\" standard without relaxing requirements due to subjective judgment.\n"
    "  Consistency Check: Whether the grading rationale aligns logically with the final score.\n"
    "  Objectivity Check: Whether judgments are based on objective facts rather than subjective speculation.\n"
    "Output Format Requirements\n"
    "【Grading Rationale】: xxx\n"
    "【List of Requirement Satisfaction Status】: [x₁, x₂, …, xᵢ, …, xₙ] (where n is the total number of requirements in the 【Rubrics】, and xᵢ indicates whether the student's answer meets the i-th requirement, with values \"yes\"/\"no\")\n"
    "【Overall Score】: x points (x is an integer, either 0 or 1.)\n\n"
    "Content to Be Graded\n"
    "【Rubrics】:\n{rubrics}\n"
    "【Student Response】:\n{response}\n"
    "\nPlease strictly output ONLY the following JSON format (do not output any other content):\n"
    "{{\n"
    '  "Grading Rationale": "Your detailed grading rationale",\n'
    '  "List of Requirement Satisfaction Status": ["yes", "no", ...],\n'
    '  "Overall Score": 0 or 1\n'
    "}}\n"
)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)

# --------------------------------------------------------------------------- model side

def clean_output(text: str | None) -> str:
    """Final answer only. Removes <think>...</think>; text after a stray </think> (chat templates that open the
    think block inside the prompt); and an unterminated <think> (generation ran out of tokens while thinking)."""
    if not text:
        return ""
    t = _THINK_BLOCK.sub("", text)
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    if "<think>" in t:
        t = t.split("<think>", 1)[0]
    return t.strip()


def clip_messages(messages: list[dict], max_chars: int | None, min_tail: int = 2000) -> tuple[list[dict], int]:
    """Shrink the conversation to about max_chars characters by cutting the middle of the longest messages first.
    Every message keeps its first part and at least `min_tail` closing characters (where the question usually is).
    Returns (messages, number of characters removed)."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    if not max_chars:
        return msgs, 0
    total = sum(len(m["content"]) for m in msgs)
    removed = 0
    for i in sorted(range(len(msgs)), key=lambda i: len(msgs[i]["content"]), reverse=True):
        excess = total - max_chars
        if excess <= 0:
            break
        c = msgs[i]["content"]
        keep = max(len(c) - excess - 64, 0)  # 64 = room for the marker
        if keep >= len(c):
            continue
        tail = min(keep, max(min_tail, keep // 2))
        head = keep - tail
        cut = len(c) - keep
        new = c[:head] + f"\n\n[... {cut} characters omitted ...]\n\n" + (c[-tail:] if tail else "")
        total -= len(c) - len(new)
        removed += cut
        msgs[i]["content"] = new
    return msgs, removed


class ModelParser:
    """Builds the input for the model under test. Only item.input.messages is used."""

    def __init__(self, max_chars: int | None = None, min_tail: int = 2000):
        self.max_chars, self.min_tail = max_chars, min_tail

    def to_messages(self, item: dict) -> tuple[list[dict], int]:
        return clip_messages(item["input"]["messages"], self.max_chars, self.min_tail)

    def to_body(self, item: dict, *, model: str | None = None, max_tokens: int | None = None,
                temperature: float | None = 0.0) -> tuple[dict, int]:
        messages, removed = self.to_messages(item)
        body: dict = {"messages": messages}
        if model:
            body["model"] = model
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        return body, removed

    @staticmethod
    def parse_output(text: str | None) -> str:
        return clean_output(text)

# --------------------------------------------------------------------------- judge side

def rubrics_text(rubrics: list) -> str:
    """Numbered rubric checklist, same as the official build_rubrics_text()."""
    if not rubrics:
        return "No specific rubrics provided."
    lines = []
    for i, rubric in enumerate(rubrics, 1):
        criteria = rubric.get("rubric_criteria", "").strip() if isinstance(rubric, dict) else str(rubric).strip()
        if criteria:
            lines.append(f"{i}. {criteria}")
    return "\n".join(lines) if lines else "No specific rubrics provided."


class JudgeParser:
    """Builds the judge input from an item WITH reference and the model's answer; parses the judge's verdict."""

    def __init__(self, judge_model: str | None = None, reasoning_effort: str | None = None):
        self.judge_model, self.reasoning_effort = judge_model, reasoning_effort

    @staticmethod
    def to_messages(item: dict, model_output: str) -> list[dict]:
        if "reference" not in item:
            raise ValueError(f"{item.get('id')}: judge input needs reference.rubrics -- use test.jsonl, not test.public.jsonl")
        prompt = JUDGE_PROMPT.format(rubrics=rubrics_text(item["reference"]["rubrics"]), response=clean_output(model_output))
        return [{"role": "user", "content": prompt}]

    def to_body(self, item: dict, model_output: str) -> dict:
        params = item.get("grader", {}).get("params", {})
        body = {"model": self.judge_model or params.get("judge_model") or DEFAULT_JUDGE_MODEL,
                "messages": self.to_messages(item, model_output)}
        effort = self.reasoning_effort or params.get("reasoning_effort")
        if effort:
            body["reasoning_effort"] = effort
        return body

    @staticmethod
    def parse_output(text: str | None) -> dict | None:
        if not text:
            return None
        t = text.strip()
        # official eval.py: strip a ```json / ``` wrapper, then json.loads
        if t.startswith("```json"):
            t = t[7:]
        if t.startswith("```"):
            t = t[3:]
        if t.endswith("```"):
            t = t[:-3]
        candidates = [t.strip()]
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            candidates.append(text[start:end + 1])  # lenient fallback: JSON surrounded by other text
        for c in candidates:
            try:
                obj = json.loads(c)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict) or "Overall Score" not in obj:
                continue
            try:
                score = int(float(obj["Overall Score"]))
            except (TypeError, ValueError):
                continue
            if score not in (0, 1):
                continue
            status = obj.get("List of Requirement Satisfaction Status", [])
            return {"score": score, "requirement_status": status if isinstance(status, list) else [],
                    "rationale": str(obj.get("Grading Rationale", ""))}
        return None

# --------------------------------------------------------------------------- I/O helpers

def load_items(path: str) -> list[dict]:
    """careerhack-eval/1.0 CL-bench items, or raw CL-bench.jsonl lines normalised to the same shape."""
    items, skipped = [], 0
    for r in read_jsonl(path):
        if "input" in r:
            if r.get("benchmark") != "clbench":
                skipped += 1
                continue
            items.append(r)
        elif "messages" in r and "metadata" in r:
            md = r["metadata"]
            items.append({"id": f"clbench:{md['task_id']}", "benchmark": "clbench", "input": {"messages": r["messages"]},
                          "meta": dict(md), "reference": {"rubrics": r.get("rubrics", [])}, "grader": {"type": "rubric_judge", "params": {}}})
        else:
            raise SystemExit(f"{path}: line is neither a careerhack-eval item nor a raw CL-bench record")
    if skipped:
        print(f"note: skipped {skipped} non-clbench item(s) in {path}")
    return items


def request_line(req_id: str, body: dict, fmt: str) -> dict:
    if fmt == "openai-batch":
        return {"custom_id": req_id, "method": "POST", "url": CHAT_URL, "body": body}
    return {"id": req_id, **body}


def read_responses(path: str) -> dict[str, dict]:
    """id -> {"text": str|None, "error": str|None}. Accepts OpenAI Batch / vLLM run_batch output
    ({"custom_id", "response": {"status_code", "body"}, "error"}) or plain {"id", "output"|"content"} lines."""
    out = {}
    for r in read_jsonl(path):
        rid = r.get("custom_id") or r.get("id")
        if "custom_id" in r and ("response" in r or "error" in r):
            resp = r.get("response") or {}
            err = r.get("error")
            if not err and resp.get("status_code", 200) != 200:
                err = f"HTTP {resp.get('status_code')}"
            try:
                text = resp["body"]["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                text = None
                err = err or "no choices in response body"
            out[rid] = {"text": text, "error": json.dumps(err) if isinstance(err, dict) else err}
        else:
            out[rid] = {"text": r.get("output", r.get("content")), "error": r.get("error")}
    return out


def _chars_summary(values: list[int]) -> str:
    if not values:
        return "n/a"
    return f"median {int(median(values)):,} / max {max(values):,} chars (~{int(median(values)) // 4:,} / {max(values) // 4:,} tokens at 4 chars/token)"

# --------------------------------------------------------------------------- CLI steps

def cmd_model_requests(a) -> None:
    if a.format == "openai-batch" and not a.model:
        raise SystemExit("--model is required for --format openai-batch")
    parser = ModelParser(a.max_chars, a.min_tail)
    items = load_items(a.items)
    rows, before, after, clipped = [], [], [], 0
    for it in items:
        body, removed = parser.to_body(it, model=a.model, max_tokens=a.max_tokens, temperature=None if a.temperature < 0 else a.temperature)
        rows.append(request_line(it["id"], body, a.format))
        before.append(sum(len(m["content"]) for m in it["input"]["messages"]))
        after.append(sum(len(m["content"]) for m in body["messages"]))
        clipped += removed > 0
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} model requests ({a.format}) -> {a.out}")
    print(f"  input before: {_chars_summary(before)}")
    if a.max_chars:
        print(f"  input after : {_chars_summary(after)}; clipped {clipped}/{len(rows)} (budget {a.max_chars:,} chars)")


def cmd_model_responses(a) -> None:
    resp = read_responses(a.responses)
    rows, errors, stripped, empty = [], 0, 0, 0
    for rid, r in resp.items():
        out = clean_output(r["text"])
        row = {"id": rid, "output": out, "raw": r["text"] or ""}
        if r["error"]:
            row["error"] = r["error"]
            errors += 1
        stripped += bool(r["text"]) and out != (r["text"] or "").strip()
        empty += not out
        rows.append(row)
    if a.items:
        missing = {it["id"] for it in load_items(a.items)} - set(resp)
        if missing:
            print(f"warning: {len(missing)} item(s) have no response (they will score 0)")
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} predictions -> {a.out}  (errors {errors}, thinking removed {stripped}, empty final answer {empty})")


def cmd_judge_requests(a) -> None:
    parser = JudgeParser(a.judge_model, a.reasoning_effort)
    items = load_items(a.items)
    if any("reference" not in it for it in items):
        raise SystemExit(f"{a.items} has no rubrics (reference): the judge needs test.jsonl / evolve.jsonl, not test.public.jsonl")
    preds = {p["id"]: p for p in read_jsonl(a.predictions)}
    rows, missing, empty = [], 0, 0
    for it in items:
        p = preds.get(it["id"])
        if p is None:
            missing += 1
            continue
        if not clean_output(p.get("output")):
            empty += 1  # official: empty output -> score 0 without calling the judge
            continue
        rows.append(request_line(it["id"], parser.to_body(it, p["output"]), a.format))
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} judge requests ({a.format}) -> {a.out}  (no prediction: {missing}, empty answer: {empty}; both score 0)")


def cmd_judge_responses(a) -> None:
    items = {it["id"]: it for it in load_items(a.items)}
    resp = read_responses(a.responses)
    rows, bad = [], []
    for rid, r in resp.items():
        it = items.get(rid)
        if it is None:
            print(f"warning: response {rid} matches no item, ignored")
            continue
        parsed = None if r["error"] else JudgeParser.parse_output(r["text"])
        meta = it.get("meta", {})
        row = {"idx": meta.get("task_id", rid), "id": rid,
               "metadata": {k: meta[k] for k in ("task_id", "context_id", "context_category", "sub_category") if k in meta}}
        if parsed is None:
            bad.append(rid)
            row.update(score=0, requirement_status=[], grading_rationale=f"judge failed ({r['error'] or 'unparseable output'}); counted as 0",
                       judge_failed=True)
        else:
            row.update(score=parsed["score"], requirement_status=parsed["requirement_status"], grading_rationale=parsed["rationale"])
        rows.append(row)
    write_jsonl(a.out, rows)
    solved = sum(r["score"] == 1 for r in rows)
    print(f"wrote {len(rows)} graded rows -> {a.out}  (score 1: {solved}, failed/unparseable: {len(bad)})")
    if bad:
        print(f"  re-send these to the judge if you want them graded instead of 0: {bad[:5]}{' ...' if len(bad) > 5 else ''}")
    print(f"  next: score.py --items {a.items} --predictions <predictions.jsonl> --clbench-graded {a.out} --out <dir>")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("model-requests", help="items -> requests for the model under test")
    p.add_argument("--items", required=True, help="test.public.jsonl / evolve.jsonl / raw CL-bench.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["plain", "openai-batch"], default="plain")
    p.add_argument("--model", default=None, help="model name in each request body (required for openai-batch)")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0, help="negative = leave unset")
    p.add_argument("--max-chars", type=int, default=None, help="character budget per conversation (default: no clipping)")
    p.add_argument("--min-tail", type=int, default=2000, help="closing characters every clipped message keeps")
    p.set_defaults(func=cmd_model_requests)

    p = sub.add_parser("model-responses", help="model responses -> predictions.jsonl")
    p.add_argument("--responses", required=True, help="OpenAI/vLLM batch output, or plain {id, output} lines")
    p.add_argument("--out", required=True)
    p.add_argument("--items", default=None, help="optional: report items without a response")
    p.set_defaults(func=cmd_model_responses)

    p = sub.add_parser("judge-requests", help="items with reference + predictions -> requests for the judge")
    p.add_argument("--items", required=True, help="test.jsonl / evolve.jsonl / raw CL-bench.jsonl (must contain rubrics)")
    p.add_argument("--predictions", required=True, help="{id, output} lines: model-responses output or runner.py predictions")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["plain", "openai-batch"], default="openai-batch")
    p.add_argument("--judge-model", default=None, help=f"default: item grader.params.judge_model or {DEFAULT_JUDGE_MODEL}")
    p.add_argument("--reasoning-effort", default=None, help=f"default: item grader.params.reasoning_effort ({DEFAULT_REASONING_EFFORT} for CL-bench)")
    p.set_defaults(func=cmd_judge_requests)

    p = sub.add_parser("judge-responses", help="judge responses -> graded.jsonl for score.py --clbench-graded")
    p.add_argument("--responses", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_judge_responses)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
