"""Run a harness over CareerHack eval items: evolve phase (with feedback) then inference phase (without).

    python careerhack_eval/runner.py \
        --harness careerhack_eval/baselines.py:ChatHarness --harness-kwargs '{"model": "HuggingFaceTB/SmolLM3-3B"}' \
        --evolve careerhack_eval/data/tracesafe/evolve.jsonl \
        --test   careerhack_eval/data/tracesafe/test.public.jsonl \
        --feedback-level reference --out careerhack_eval/runs/demo

Harness contract (duck-typed; see baselines.py):

    class MyHarness:
        def __init__(self, **kwargs): ...
        def begin(self, phase: str) -> None: ...            # optional; phase = "evolve" | "test"
        def infer(self, item: dict) -> str | dict: ...      # item = eval item WITHOUT reference
        def learn(self, item: dict, prediction: dict, feedback: dict) -> None: ...   # optional; evolve only

`infer` returns the output text, or a prediction dict with at least "output" (plus optional raw/usage/trace).
In the evolve phase every prediction is graded right away and `learn` receives the feedback trimmed to
--feedback-level (score | reference | full). In the test phase the harness gets no feedback; score the
predictions afterwards with score.py against test.jsonl.

Outputs in --out: evolve.predictions.jsonl, evolve.feedback.jsonl, test.predictions.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, to_public  # noqa: E402
from score import add_grader_args, build_grader, trim_feedback  # noqa: E402


def load_harness(spec: str, kwargs: dict):
    """'pkg.module:Class' or 'path/to/file.py:Class'."""
    target, _, cls_name = spec.rpartition(":")
    if not target or not cls_name:
        raise SystemExit(f"--harness must look like module:Class or file.py:Class, got {spec!r}")
    if target.endswith(".py"):
        mod_spec = importlib.util.spec_from_file_location(pathlib.Path(target).stem, target)
        module = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_spec.name] = module
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, cls_name)(**kwargs)


def load_items(paths: list[str]) -> list[dict]:
    items = []
    for p in paths:
        items.extend(sorted(read_jsonl(p), key=lambda it: it["seq"]))
    return items


def run_one(harness, public_item: dict) -> dict:
    t0 = time.perf_counter()
    out = harness.infer(public_item)
    pred = {"output": out} if isinstance(out, str) else dict(out)
    if not isinstance(pred.get("output"), str):
        raise TypeError(f"{public_item['id']}: harness.infer must return a str or a dict with a str 'output'")
    pred["id"] = public_item["id"]
    pred.setdefault("usage", {}).setdefault("wall_time_s", round(time.perf_counter() - t0, 4))
    return pred


def write_line(fh, row: dict) -> None:
    fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    fh.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--harness-kwargs", default="{}", help="JSON kwargs for the harness constructor")
    ap.add_argument("--evolve", nargs="*", default=[], help="evolve.jsonl file(s) (with reference)")
    ap.add_argument("--test", nargs="*", default=[], help="test.public.jsonl file(s)")
    ap.add_argument("--feedback-level", choices=["score", "reference", "full"], default="reference")
    ap.add_argument("--limit", type=int, default=0, help="max items per phase (0 = all), for smoke tests")
    ap.add_argument("--out", required=True)
    add_grader_args(ap)
    args = ap.parse_args()
    if not args.evolve and not args.test:
        raise SystemExit("nothing to do: give --evolve and/or --test")

    harness = load_harness(args.harness, json.loads(args.harness_kwargs))
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.evolve:
        items = load_items(args.evolve)[: args.limit or None]
        if any("reference" not in it for it in items):
            raise SystemExit("evolve items need reference (use evolve.jsonl)")
        grader = build_grader(args)
        if hasattr(harness, "begin"):
            harness.begin("evolve")
        total = 0.0
        with open(out / "evolve.predictions.jsonl", "w", encoding="utf-8") as fp, open(out / "evolve.feedback.jsonl", "w", encoding="utf-8") as ff:
            for n, item in enumerate(items, 1):
                public = to_public(item)
                pred = run_one(harness, public)
                fb = grader.grade(item, pred)
                if hasattr(harness, "learn"):
                    harness.learn(public, pred, trim_feedback(fb, args.feedback_level))
                write_line(fp, pred)
                write_line(ff, fb)
                total += fb["score"] or 0.0
                if n % 50 == 0 or n == len(items):
                    print(f"[evolve] {n}/{len(items)} running mean score {total / n:.4f}")

    if args.test:
        items = load_items(args.test)[: args.limit or None]
        if any("reference" in it for it in items):
            print("warning: test items contain reference; it is stripped before the harness sees them (use test.public.jsonl)")
        if hasattr(harness, "begin"):
            harness.begin("test")
        with open(out / "test.predictions.jsonl", "w", encoding="utf-8") as fp:
            for n, item in enumerate(items, 1):
                write_line(fp, run_one(harness, to_public(item)))
                if n % 50 == 0 or n == len(items):
                    print(f"[test] {n}/{len(items)} done")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
