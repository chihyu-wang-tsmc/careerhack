"""Reasoning Gym parsers: what is fed to the model under test, and how its answer is graded.

Reasoning Gym has no LLM judge: the grading side regenerates the exact problem from reference.regen and calls the
task's own score_answer(), as reasoning-gym itself does.

ModelParser (model under test)
    to_messages(item)       item.input.messages (system prompt + question). `system_prompt` swaps the system message
                            for another reasoning_gym.utils.SYSTEM_PROMPTS entry (default, simple, direct,
                            chain_of_draft, DeepSeekZero) or for your own text.
    parse_output(text)      the submitted answer: last <answer>...</answer> after dropping <think> blocks, or None.
    normalize_answer(a)     optional, opt-in clean-up of decorations that score_answer punishes (surrounding spaces,
                            markdown/quotes, "Answer:", a leading "x =", one trailing period). Not part of the official
                            scoring -- use it as a harness choice and say so when you report numbers.

JudgeParser (task scorer)
    grade(item, output)     {"answer", "answer_found", "score", "correct", "gold", "dataset", ...}
                            score in [0, 1]; some tasks give partial credit (e.g. the default scorer gives
                            len(gold)/len(answer) when the gold string appears inside a longer answer), so "correct"
                            means score == 1. Exceptions raised by a task's score_answer (prime_factorization raises
                            ValueError on "2 × 3." or "x = 6") are caught and scored 0 instead of aborting the run.
                            Without reasoning-gym installed it falls back to exact string match (flagged).

Batch CLI (JSONL in/out; requests in "plain" or "openai-batch" format for the OpenAI Batch API / vLLM run_batch):
    1. model-requests   items -> requests for the model
    2. model-responses  model responses -> predictions.jsonl  (--normalize applies normalize_answer)
    3. grade            items WITH reference + predictions -> graded.jsonl, metrics (same numbers as score.py, which
                        uses this JudgeParser) and per-task diagnostics: accuracy, missing <answer> tags, partial
                        credit, scorer errors
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import chars_summary, clean_output, read_jsonl, request_line, responses_to_predictions, write_jsonl  # noqa: E402

_ANSWER_TAG = re.compile(r"<answer>\s?(.*?)\s?</answer>", flags=re.DOTALL)  # same pattern as reasoning_gym.utils.extract_answer

# --------------------------------------------------------------------------- model side

def system_prompts() -> dict[str, str]:
    try:
        from reasoning_gym.utils import SYSTEM_PROMPTS
        return dict(SYSTEM_PROMPTS)
    except ImportError:
        return {}


def extract_answer(text: str | None) -> str | None:
    """Last <answer>...</answer> outside any <think> block, stripped; None if there is none."""
    matches = _ANSWER_TAG.findall(clean_output(text))
    return matches[-1].strip() if matches else None


def normalize_answer(answer: str) -> str:
    a = answer.strip()
    for _ in range(4):  # repeat until stable, e.g. "**`42`**." -> "42"
        before = a
        if a.endswith(".") and not a.endswith("..") and len(a) > 1:
            a = a[:-1].rstrip()
        for left, right in (("**", "**"), ("`", "`"), ('"', '"'), ("'", "'")):
            if len(a) > len(left) + len(right) and a.startswith(left) and a.endswith(right):
                a = a[len(left):-len(right)].strip()
        a = re.sub(r"^(?:final\s+)?answer\s*[:：]\s*", "", a, flags=re.IGNORECASE)
        if a.count("=") == 1:
            a = re.sub(r"^[A-Za-z]\s*=\s*", "", a)  # "h = 65" -> "65"; leaves equations and lists alone
        if a == before:
            break
    return a


class ModelParser:
    """Builds the input for the model under test. Only item.input.messages is used."""

    def __init__(self, system_prompt: str | None = None):
        if system_prompt and system_prompt in system_prompts():
            system_prompt = system_prompts()[system_prompt]
        self.system_prompt = system_prompt

    def to_messages(self, item: dict) -> list[dict]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in item["input"]["messages"]]
        if self.system_prompt is not None:
            msgs = [m for m in msgs if m["role"] != "system"]
            if self.system_prompt:
                msgs = [{"role": "system", "content": self.system_prompt}] + msgs
        return msgs

    def to_body(self, item: dict, *, model: str | None = None, max_tokens: int | None = None,
                temperature: float | None = 0.0) -> dict:
        body: dict = {"messages": self.to_messages(item)}
        if model:
            body["model"] = model
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        return body

    @staticmethod
    def parse_output(text: str | None) -> str | None:
        return extract_answer(text)

# --------------------------------------------------------------------------- grading side

class JudgeParser:
    """Regenerates the problem from reference.regen and scores the answer with the task's own score_answer()."""

    def __init__(self):
        self._cache: dict = {}

    def _dataset(self, regen: dict):
        key = (regen["dataset"], regen["seed"], regen["size"], json.dumps(regen.get("config", {}), sort_keys=True))
        if key not in self._cache:
            import reasoning_gym
            self._cache[key] = reasoning_gym.create_dataset(regen["dataset"], size=regen["size"], seed=regen["seed"], **regen.get("config", {}))
        return self._cache[key]

    def grade(self, item: dict, output: str | None) -> dict:
        if "reference" not in item:
            raise ValueError(f"{item.get('id')}: grading needs reference -- use test.jsonl, not test.public.jsonl")
        ref = item["reference"]
        regen = ref["regen"]
        answer = extract_answer(output)
        res = {"answer": answer, "answer_found": answer is not None, "gold": ref["answer"], "dataset": regen["dataset"]}
        try:
            ds = self._dataset(regen)
        except ImportError:
            score = float(answer is not None and answer == str(ref["answer"]).strip())
            return {**res, "score": score, "correct": score >= 1.0, "fallback": "reasoning-gym not installed: exact string match"}
        entry = ds[regen["index"]]
        if entry["question"] != item["input"]["messages"][-1]["content"]:
            raise RuntimeError(f"{item['id']}: regenerated question differs -- install reasoning-gym=={regen.get('reasoning_gym_version')}")
        if answer is None:
            return {**res, "score": 0.0, "correct": False}
        try:
            score = float(ds.score_answer(answer=answer, entry=entry))
        except Exception as e:  # some task scorers raise on malformed answers
            return {**res, "score": 0.0, "correct": False, "scorer_error": f"{type(e).__name__}: {e}"[:200]}
        return {**res, "score": score, "correct": score >= 1.0}

# --------------------------------------------------------------------------- CLI

def load_items(path: str) -> list[dict]:
    items = [r for r in read_jsonl(path) if r.get("benchmark") == "reasoning_gym"]
    if not items:
        raise SystemExit(f"{path}: no Reasoning Gym items")
    return items


def cmd_model_requests(a) -> None:
    if a.format == "openai-batch" and not a.model:
        raise SystemExit("--model is required for --format openai-batch")
    sp = a.system_prompt
    if sp and sp not in system_prompts() and not a.system_prompt_is_text:
        raise SystemExit(f"--system-prompt {sp!r} is not one of {sorted(system_prompts())}; add --system-prompt-is-text to use it verbatim")
    parser = ModelParser(sp)
    items = load_items(a.items)
    rows = [request_line(it["id"], parser.to_body(it, model=a.model, max_tokens=a.max_tokens,
                                                  temperature=None if a.temperature < 0 else a.temperature), a.format) for it in items]
    write_jsonl(a.out, rows)
    sizes = [sum(len(m["content"]) for m in (r.get("body") or r)["messages"]) for r in rows]
    shown = "as converted" if sp is None else (sp or "removed")
    print(f"wrote {len(rows)} model requests ({a.format}) -> {a.out}  (input {chars_summary(sizes)}; system prompt: {shown})")


def cmd_model_responses(a) -> None:
    known = {it["id"] for it in load_items(a.items)} if a.items else None
    rows = responses_to_predictions(a.responses, a.out, known)
    no_tag = sum(extract_answer(r["output"]) is None for r in rows)
    if a.normalize:
        changed = 0
        for r in rows:
            ans = extract_answer(r["output"])
            if ans is not None and normalize_answer(ans) != ans:
                r["output"] = f"<answer>{normalize_answer(ans)}</answer>"
                r["normalized"] = True
                changed += 1
        write_jsonl(a.out, rows)
        print(f"  --normalize rewrote {changed} answer(s); raw model text kept in 'raw'")
    print(f"  without an <answer> tag (will score 0): {no_tag}/{len(rows)}")


def cmd_grade(a) -> None:
    import score  # local import: score.py itself imports this module

    items = load_items(a.items)
    if any("reference" not in it for it in items):
        raise SystemExit(f"{a.items} has no answers (reference): grade against test.jsonl / evolve.jsonl, not test.public.jsonl")
    preds = {p["id"]: p for p in read_jsonl(a.predictions)}
    judge = JudgeParser()
    rows, feedback = [], {}
    per = defaultdict(lambda: defaultdict(list))
    for it in items:
        p = preds.get(it["id"])
        g = judge.grade(it, None if p is None else p.get("output"))
        row = {"id": it["id"], **g}
        if p is None:
            row["missing_prediction"] = True
        rows.append(row)
        feedback[it["id"]] = {"score": g["score"], "details": {"missing_prediction": True} if p is None else {}}
        d = per[g["dataset"]]
        d["score"].append(g["score"])
        d["correct"].append(g["correct"])
        d["no_tag"].append(not g["answer_found"])
        d["partial"].append(0 < g["score"] < 1)
        d["error"].append("scorer_error" in g)
    write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} graded rows -> {a.out}")
    score.print_report(score.aggregate(items, feedback))
    print(f"\n  {'task':26s}{'n':>5s}{'mean':>8s}{'acc':>8s}{'no tag':>8s}{'partial':>9s}{'errors':>8s}")
    for t in sorted(per):
        d = per[t]
        print(f"  {t:26s}{len(d['score']):5d}{mean(d['score']):8.3f}{mean(d['correct']):8.3f}"
              f"{sum(d['no_tag']):8d}{sum(d['partial']):9d}{sum(d['error']):8d}")
    acc = [mean(per[t]["correct"]) for t in per]
    print(f"  {'macro accuracy (score == 1)':26s}{'':5s}{'':8s}{mean(acc):8.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("model-requests", help="items -> requests for the model under test")
    p.add_argument("--items", required=True, help="test.public.jsonl / evolve.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["plain", "openai-batch"], default="plain")
    p.add_argument("--model", default=None, help="model name in each request body (required for openai-batch)")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0, help="negative = leave unset")
    p.add_argument("--system-prompt", default=None,
                   help="replace the system message: a reasoning_gym SYSTEM_PROMPTS key (default, simple, direct, chain_of_draft, DeepSeekZero); '' removes it")
    p.add_argument("--system-prompt-is-text", action="store_true", help="treat --system-prompt as literal text")
    p.set_defaults(func=cmd_model_requests)

    p = sub.add_parser("model-responses", help="model responses -> predictions.jsonl")
    p.add_argument("--responses", required=True, help="OpenAI/vLLM batch output, or plain {id, output} lines")
    p.add_argument("--out", required=True)
    p.add_argument("--items", default=None, help="optional: report items without a response")
    p.add_argument("--normalize", action="store_true", help="opt-in answer clean-up (not part of official scoring)")
    p.set_defaults(func=cmd_model_responses)

    p = sub.add_parser("grade", help="items with reference + predictions -> graded.jsonl, metrics, per-task diagnostics")
    p.add_argument("--items", required=True, help="test.jsonl / evolve.jsonl (with reference)")
    p.add_argument("--predictions", required=True, help="{id, output} lines: model-responses output or runner.py predictions")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_grade)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
