"""CL-bench -> CareerHack unified eval format (memory_context track).

    python careerhack_eval/convert_clbench.py --src ../chihyu-wang-tsmc/cl-bench/CL-bench.jsonl --out careerhack_eval/data

Input: CL-bench.jsonl (HF tencent/CL-bench, or the chihyu-wang-tsmc/CL-bench copy), 1,899 tasks over 500
contexts. `messages` are passed through unchanged; `rubrics` go to the private reference.

Split: by context_id (tasks of one context share the same long document), stratified by
context_category, so test contexts are never seen during evolve.

Grading is the official CL-bench protocol (Tencent-Hunyuan/CL-bench eval.py): an LLM judge checks every
rubric and the task scores 1 only if all rubrics pass. See score.py.

License: CL-bench is evaluation-only. It must not be used for training, fine-tuning, calibrating,
distilling, adapting or any other parameter update -- an evolving harness may only change non-parametric
state (memory, notes, prompts, skills) on it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCHEMA_VERSION, assign_seq, group_split, print_manifest, write_release  # noqa: E402

LICENSE = {
    "name": "CL-bench License Terms (evaluation-only)",
    "parameter_update_allowed": False,
    "notes": "Use solely for evaluation/testing/benchmarking. No training, fine-tuning, calibrating, distilling, adapting or "
             "parameter updating. Keep the Tencent copyright and permission notice in copies.",
}


def build_items(src: str, judge_model: str, reasoning_effort: str) -> list[dict]:
    items = []
    with open(src, encoding="utf-8") as fh:
        for order, line in enumerate(fh):
            rec = json.loads(line)
            md = rec["metadata"]
            msgs = [{"role": m["role"], "content": m["content"]} for m in rec["messages"]]
            items.append({
                "schema_version": SCHEMA_VERSION,
                "id": f"clbench:{md['task_id']}",
                "benchmark": "clbench",
                "track": "memory_context",
                "split": None,
                "group_id": f"clbench:ctx:{md['context_id']}",
                "seq": 0,
                "input": {"messages": msgs},
                "output_spec": {
                    "type": "free_text",
                    "extract": "none",
                    "instructions": "Answer the last user turn using the provided context. Graded by an LLM judge against hidden rubrics; all must pass.",
                },
                "grader": {
                    "type": "rubric_judge",
                    "params": {"protocol": "clbench-official", "judge_model": judge_model, "reasoning_effort": reasoning_effort, "all_or_nothing": True},
                },
                "reference": {"rubrics": rec["rubrics"]},
                "meta": {
                    "context_category": md["context_category"],
                    "sub_category": md["sub_category"],
                    "context_id": md["context_id"],
                    "task_id": md["task_id"],
                    "n_user_turns": sum(m["role"] == "user" for m in msgs),
                    "n_chars": sum(len(m["content"]) for m in msgs),
                },
                "license": LICENSE,
                "_order": order,
            })
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="path to CL-bench.jsonl")
    ap.add_argument("--out", default="careerhack_eval/data")
    ap.add_argument("--evolve-ratio", type=float, default=0.3, help="target share of tasks per context_category in evolve (default 0.3)")
    ap.add_argument("--judge-model", default="gpt-5.1", help="official default judge")
    ap.add_argument("--reasoning-effort", default="low", help="official default for CL-bench")
    ap.add_argument("--salt", default="careerhack-2026")
    args = ap.parse_args()

    items = build_items(args.src, args.judge_model, args.reasoning_effort)
    cat_of = lambda it: it["meta"]["context_category"]  # noqa: E731
    totals = Counter(cat_of(it) for it in items)
    assignment = group_split(
        items, group_of=lambda it: it["group_id"], stratum_of=cat_of,
        evolve_quota={c: round(args.evolve_ratio * n) for c, n in totals.items()}, salt=args.salt,
    )
    for it in items:
        it["split"] = assignment[it["group_id"]]
    items = assign_seq(items, args.salt)
    manifest = write_release(args.out, "clbench", items, stratum_of=cat_of, settings={
        "evolve_ratio": args.evolve_ratio, "split_by": "context_id", "judge_model": args.judge_model,
        "reasoning_effort": args.reasoning_effort,
    })
    print_manifest(manifest)


if __name__ == "__main__":
    main()
