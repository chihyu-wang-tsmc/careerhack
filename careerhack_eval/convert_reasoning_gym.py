"""Reasoning Gym -> CareerHack unified eval format (math track).

    pip install reasoning-gym==0.1.25
    python careerhack_eval/convert_reasoning_gym.py --out careerhack_eval/data --test-seed <secret>

Problems are generated, not downloaded: the evolve split uses --evolve-seed, the test split uses
--test-seed (keep it secret until the event; anyone who knows it can regenerate the answers). Each task
gets its own derived seed, stored in the private reference so score.py can regenerate the exact entry
and grade it with the dataset's own score_answer().

Reasoning Gym metadata often contains the answer (e.g. `result`, `answer_value`, `real_solutions`), so it
only goes to the private reference; public `meta` holds just the task name and its config.

Default task list favours purely procedural generators. `gsm_symbolic` templates are rewritten GSM8K
*test* questions (numbers/names randomised), so keep it as the word-problem slice but expect some
structural contamination.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCHEMA_VERSION, assign_seq, print_manifest, stable_hash, write_release  # noqa: E402

DEFAULT_TASKS = [
    "basic_arithmetic", "chain_sum", "decimal_arithmetic", "prime_factorization", "gcd", "lcm",
    "fraction_simplification", "simple_equations", "polynomial_equations", "gsm_symbolic",
]

LICENSE = {
    "name": "Apache-2.0",
    "parameter_update_allowed": True,
    "notes": "reasoning-gym is Apache-2.0. gsm_symbolic is derived from GSM8K test questions (MIT).",
}


def task_seed(base_seed: int, task: str) -> int:
    return int(stable_hash("rg-seed", base_seed, task)[:8], 16)


def build_split(rg, system_prompt: str, tasks: list[str], task_config: dict, split: str, base_seed: int, size: int, version: str, order0: int) -> tuple[list[dict], list[str]]:
    """Returns (items, ids dropped because their own gold answer does not score 1.0)."""
    items, unscorable = [], []
    order = order0
    for name in tasks:
        cfg = task_config.get(name, {})
        seed = task_seed(base_seed, name)
        ds = rg.create_dataset(name, size=size, seed=seed, **cfg)
        for idx in range(size):
            entry = ds[idx]
            iid = f"rg:{name}:{split}:{idx:04d}"
            # Self-check: a few generated items are broken upstream (e.g. gsm_symbolic producing a negative
            # age, whose scorer regex cannot match "-1"), so even the gold answer would not score 1.0.
            if ds.score_answer(answer=entry["answer"], entry=entry) < 1.0:
                unscorable.append(iid)
                continue
            items.append({
                "schema_version": SCHEMA_VERSION,
                "id": iid,
                "benchmark": "reasoning_gym",
                "track": "math",
                "split": split,
                "group_id": iid,
                "seq": 0,
                "input": {"messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": entry["question"]},
                ]},
                "output_spec": {
                    "type": "short_answer",
                    "extract": "answer_tag",
                    "instructions": "Put only the final answer inside <answer>...</answer>; reasoning goes outside the tags.",
                },
                "grader": {"type": "reasoning_gym", "params": {"dataset": name}},
                "reference": {
                    "answer": entry["answer"],
                    "regen": {"dataset": name, "seed": seed, "size": size, "index": idx, "config": cfg, "reasoning_gym_version": version},
                    "rg_metadata": entry.get("metadata", {}),
                },
                "meta": {"dataset": name, "rg_category": ds.category, "config": cfg},
                "license": LICENSE,
                "_order": order,
            })
            order += 1
    return items, unscorable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="careerhack_eval/data")
    ap.add_argument("--tasks", default=",".join(DEFAULT_TASKS), help="comma-separated reasoning-gym dataset names")
    ap.add_argument("--task-config", default="{}", help='JSON: per-task create_dataset kwargs, e.g. \'{"basic_arithmetic": {"max_terms": 4}}\'')
    ap.add_argument("--evolve-seed", type=int, default=20261201)
    ap.add_argument("--evolve-size", type=int, default=20, help="items per task in evolve (default 20)")
    ap.add_argument("--test-seed", type=int, default=None, help="SECRET; or set CAREERHACK_RG_TEST_SEED")
    ap.add_argument("--test-size", type=int, default=50, help="items per task in test (default 50)")
    ap.add_argument("--system-prompt", default="default", help="key of reasoning_gym.utils.SYSTEM_PROMPTS (default: default)")
    ap.add_argument("--salt", default="careerhack-2026")
    args = ap.parse_args()

    try:
        import reasoning_gym as rg
        from reasoning_gym.utils import SYSTEM_PROMPTS
    except ImportError as e:
        raise SystemExit(f"reasoning-gym is not importable ({e}); pip install reasoning-gym==0.1.25") from e

    test_seed = args.test_seed if args.test_seed is not None else os.environ.get("CAREERHACK_RG_TEST_SEED")
    if test_seed is None:
        raise SystemExit("--test-seed (or CAREERHACK_RG_TEST_SEED) is required and must stay secret")
    test_seed = int(test_seed)
    if test_seed == args.evolve_seed:
        raise SystemExit("test seed must differ from evolve seed")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    task_config = json.loads(args.task_config)
    version = importlib.metadata.version("reasoning-gym")
    system_prompt = SYSTEM_PROMPTS[args.system_prompt]

    evolve, bad_e = build_split(rg, system_prompt, tasks, task_config, "evolve", args.evolve_seed, args.evolve_size, version, 0)
    test, bad_t = build_split(rg, system_prompt, tasks, task_config, "test", test_seed, args.test_size, version, len(evolve))
    if bad_e or bad_t:
        print(f"dropped {len(bad_e) + len(bad_t)} item(s) whose gold answer does not score 1.0: {bad_e + bad_t}")
    test_questions = {it["input"]["messages"][-1]["content"] for it in test}
    dupes = [it for it in evolve if it["input"]["messages"][-1]["content"] in test_questions]
    evolve = [it for it in evolve if it not in dupes]
    if dupes:
        print(f"dropped {len(dupes)} evolve item(s) whose question also appears in test: {Counter(it['meta']['dataset'] for it in dupes)}")

    items = assign_seq(evolve + test, args.salt)
    manifest = write_release(args.out, "reasoning_gym", items, stratum_of=lambda it: it["meta"]["dataset"], settings={
        "tasks": tasks, "task_config": task_config, "evolve_seed": args.evolve_seed, "evolve_size": args.evolve_size,
        "test_size": args.test_size, "test_seed": "<secret>", "system_prompt": args.system_prompt,
        "reasoning_gym_version": version, "dropped_evolve_duplicates": len(dupes),
        "dropped_unscorable": {"evolve": bad_e, "test": len(bad_t)},
    })
    print_manifest(manifest)


if __name__ == "__main__":
    main()
