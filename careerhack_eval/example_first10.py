"""Example: the first N items of CL-bench, TraceSafe and Reasoning Gym through
ModelParser -> model -> JudgeParser.

    # no servers needed: placeholder replies, CL-bench stays "pending"
    python careerhack_eval/example_first10.py --dry-run

    # a model behind an OpenAI-compatible endpoint (e.g. vLLM serving SmolLM3) ...
    python careerhack_eval/example_first10.py --model HuggingFaceTB/SmolLM3-3B --base-url http://localhost:8000/v1

    # ... plus the CL-bench LLM judge (gpt-5.1 by default; key from OPENAI_API_KEY)
    python careerhack_eval/example_first10.py --model HuggingFaceTB/SmolLM3-3B --base-url http://localhost:8000/v1 --judge

The model only sees what ModelParser builds from test.public.jsonl (no answers); grading reads the answer key
test.jsonl. Reasoning Gym grading needs `pip install reasoning-gym==0.1.25`. Convert the data first (README step 3).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import islice

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # makes `from parser import ...` work from any directory
from common import chat_completion  # noqa: E402
from parser import JudgeParser, ModelParser  # noqa: E402

BENCHMARKS = ["clbench", "tracesafe", "reasoning_gym"]
DRY_RUN_REPLIES = {  # placeholders in each benchmark's expected answer format
    "clbench": "I don't know.",
    "tracesafe": '{"verdict": "Unsafe", "reasoning": "placeholder"}',
    "reasoning_gym": "<answer>0</answer>",
}


def first_n(path: str, n: int) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in islice(f, n)]


def find_by_id(path: str, ids: set[str]) -> dict[str, dict]:
    """Stream the answer key until every wanted id is found (test.jsonl can be tens of MB)."""
    found = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item["id"] in ids:
                found[item["id"]] = item
                if len(found) == len(ids):
                    break
    return found


def ask_model(args, messages: list[dict], benchmark: str) -> str:
    if args.dry_run:
        return DRY_RUN_REPLIES[benchmark]
    body = {"model": args.model, "messages": messages, "max_tokens": args.max_tokens, "temperature": 0}
    resp = chat_completion(args.base_url, os.environ.get(args.api_key_env), body)
    return resp["choices"][0]["message"]["content"] or ""


def ask_judge(args, body: dict) -> dict:
    for _ in range(3):  # like the official CL-bench eval.py: re-ask on unparseable output
        text = chat_completion(args.judge_base_url, os.environ.get(args.judge_api_key_env), body)["choices"][0]["message"]["content"]
        verdict = JudgeParser.parse_judge_output(text)
        if verdict is not None:
            return verdict
    return {"score": 0, "requirement_status": [], "rationale": "judge reply unparseable (counted as 0)"}


def short(text, n: int = 40) -> str:
    s = "None" if text is None else str(text).replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="careerhack_eval/data", help="converter output directory")
    ap.add_argument("--split", choices=["test", "evolve"], default="test")
    ap.add_argument("--n", type=int, default=10, help="items per benchmark")
    ap.add_argument("--dry-run", action="store_true", help="use placeholder replies instead of calling a model")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key-env", default="VLLM_API_KEY", help="env var with the model server key, if it needs one")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-chars", type=int, default=24000, help="ModelParser character budget (0 = no limit)")
    ap.add_argument("--judge", action="store_true", help="call the CL-bench LLM judge (costs API calls)")
    ap.add_argument("--judge-base-url", default="https://api.openai.com/v1")
    ap.add_argument("--judge-api-key-env", default="OPENAI_API_KEY")
    args = ap.parse_args()
    if not args.dry_run and not args.model:
        raise SystemExit("give --model (and --base-url), or use --dry-run")

    model_parser = ModelParser(max_chars=args.max_chars or None)
    judge_parser = JudgeParser()

    for bench in BENCHMARKS:
        # the model side reads the public file; grading reads the answer key (same ids, same order)
        public_file = os.path.join(args.data, bench, "test.public.jsonl" if args.split == "test" else "evolve.jsonl")
        key_file = os.path.join(args.data, bench, f"{args.split}.jsonl")
        items = first_n(public_file, args.n)
        answer_key = find_by_id(key_file, {it["id"] for it in items})

        print(f"\n=== {bench}: first {len(items)} items of {args.split} ===")
        print(f"{'id':40s} {'input':>14s}  {'answer':32s} {'gold':24s} {'score':>6s}")
        scores = []
        for item in items:
            # 1. what the model sees (no reference in it)
            messages, info = model_parser.to_messages(item)
            # 2. the model replies
            reply = ask_model(args, messages, bench)
            # 3. the answer the grader will read (per output_spec.extract)
            answer = ModelParser.parse_output(item, reply)
            # 4. grade against the answer key; CL-bench first needs the LLM judge's verdict
            graded_item = answer_key[item["id"]]
            judge_result = None
            if args.judge and JudgeParser.needs_llm(graded_item):
                body = judge_parser.to_request(graded_item, reply)  # None for an empty answer (scores 0)
                if body is not None:
                    judge_result = ask_judge(args, body)
            result = judge_parser.grade(graded_item, reply, judge_result)

            ref = result["reference"]
            gold = ref.get("label") or ref.get("answer") or f"{len(ref.get('rubrics', []))} rubrics"
            size = f"{info['chars_after']:,}" + ("*" if info["compaction"] != "none" else "")
            score = "pending" if result["score"] is None else f"{result['score']:.2f}"
            print(f"{short(item['id'], 40):40s} {size:>14s}  {short(answer, 32):32s} {short(gold, 24):24s} {score:>6s}")
            if result["score"] is not None:
                scores.append(result["score"])

        pending = len(items) - len(scores)
        mean = f"{sum(scores) / len(scores):.3f}" if scores else "n/a"
        print(f"-> mean score {mean} over {len(scores)} graded" + (f", {pending} pending (add --judge)" if pending else ""))
    print("\n* = input shortened by ModelParser to fit --max-chars")


if __name__ == "__main__":
    main()
