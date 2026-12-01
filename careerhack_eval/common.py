"""Shared helpers for the CareerHack unified eval format (schema_version careerhack-eval/1.0).

Release layout written by every converter, one directory per benchmark:

    <out>/<benchmark>/evolve.jsonl        evolve split, with `reference` (harness never sees it before predicting)
    <out>/<benchmark>/test.jsonl          test split, with `reference`  -> organizer-only answer key
    <out>/<benchmark>/test.public.jsonl   test split, `reference` removed -> what the harness gets
    <out>/<benchmark>/manifest.json       counts per split / stratum, converter settings
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections import Counter, defaultdict
from typing import Any, Callable, Iterable

SCHEMA_VERSION = "careerhack-eval/1.0"
SCHEMA_DIR = pathlib.Path(__file__).resolve().parent / "schema"
SPLITS = ("evolve", "test")


def stable_hash(*parts: Any) -> str:
    """Deterministic hex digest of the given parts (used for ids, groups and split order)."""
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def read_jsonl(path: str | pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: str | pathlib.Path, rows: Iterable[dict]) -> int:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def to_public(item: dict) -> dict:
    """The view a harness is allowed to see: everything except `reference`."""
    return {k: v for k, v in item.items() if k != "reference"}


def group_split(
    items: list[dict],
    *,
    group_of: Callable[[dict], str],
    stratum_of: Callable[[dict], str],
    evolve_quota: dict[str, int],
    salt: str,
) -> dict[str, str]:
    """Assign whole groups to evolve/test.

    Groups are visited in salted-hash order; a group goes to evolve only if adding it keeps every
    stratum it touches within its evolve quota. Everything else goes to test. Deterministic for a
    given salt, never splits a group, and lands close to the quota per stratum.
    """
    groups: dict[str, Counter] = defaultdict(Counter)
    for it in items:
        groups[group_of(it)][stratum_of(it)] += 1
    used: Counter = Counter()
    assignment: dict[str, str] = {}
    for g in sorted(groups, key=lambda g: stable_hash(salt, "group", g)):
        counts = groups[g]
        fits = all(used[s] + c <= evolve_quota.get(s, 0) for s, c in counts.items())
        if fits:
            used.update(counts)
            assignment[g] = "evolve"
        else:
            assignment[g] = "test"
    return assignment


def assign_seq(items: list[dict], salt: str) -> list[dict]:
    """Order items within each split: groups in salted-hash order, a group's items contiguous and
    in their original order. Writes `seq` and returns the items sorted by (split, seq)."""
    out = []
    for split in SPLITS:
        part = [it for it in items if it["split"] == split]
        part.sort(key=lambda it: (stable_hash(salt, "seq", it["group_id"]), it["_order"]))
        for i, it in enumerate(part):
            it["seq"] = i
        out.extend(part)
    return out


def _validator(name: str):
    try:
        import jsonschema  # optional dependency
    except ImportError:
        return None
    schema = json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def validate_items(items: list[dict], *, require_reference: bool) -> list[str]:
    """Schema-check items (if jsonschema is installed) plus the cross-field rules the schema can't express."""
    errors: list[str] = []
    v = _validator("eval_item.schema.json")
    seen: set[str] = set()
    for it in items:
        if v is not None:
            for e in v.iter_errors(it):
                errors.append(f"{it.get('id')}: {'/'.join(map(str, e.path))}: {e.message}")
        if it.get("id") in seen:
            errors.append(f"{it.get('id')}: duplicate id")
        seen.add(it.get("id"))
        if require_reference and "reference" not in it:
            errors.append(f"{it.get('id')}: missing reference")
    group_splits: dict[str, set] = defaultdict(set)
    for it in items:
        group_splits[it["group_id"]].add(it["split"])
    errors += [f"group {g} spans splits {sorted(s)}" for g, s in group_splits.items() if len(s) > 1]
    return errors


def write_release(out_dir: str | pathlib.Path, benchmark: str, items: list[dict], *, stratum_of: Callable[[dict], str], settings: dict) -> dict:
    """Validate and write evolve.jsonl / test.jsonl / test.public.jsonl / manifest.json."""
    for it in items:
        it.pop("_order", None)
    errors = validate_items(items, require_reference=True)
    if errors:
        raise SystemExit(f"{len(errors)} validation error(s), first ones:\n  " + "\n  ".join(errors[:10]))
    out = pathlib.Path(out_dir) / benchmark
    by_split = {s: [it for it in items if it["split"] == s] for s in SPLITS}
    write_jsonl(out / "evolve.jsonl", by_split["evolve"])
    write_jsonl(out / "test.jsonl", by_split["test"])
    write_jsonl(out / "test.public.jsonl", (to_public(it) for it in by_split["test"]))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": benchmark,
        "counts": {s: len(v) for s, v in by_split.items()},
        "groups": {s: len({it["group_id"] for it in v}) for s, v in by_split.items()},
        "per_stratum": {
            s: dict(sorted(Counter(stratum_of(it) for it in v).items())) for s, v in by_split.items()
        },
        "settings": settings,
        "files": {
            "evolve.jsonl": "evolve split incl. reference (runner hides reference until feedback)",
            "test.jsonl": "test split incl. reference -- ORGANIZER ONLY answer key",
            "test.public.jsonl": "test split without reference -- give this to the harness",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def chat_completion(base_url: str, api_key: str | None, payload: dict, *, timeout: float = 600, retries: int = 3) -> dict:
    """POST {base_url}/chat/completions to any OpenAI-compatible server (OpenAI, vLLM, Ollama...), stdlib only."""
    import time
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})},
        method="POST",
    )
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chat completion failed after {retries} attempts: {last}")


def print_manifest(manifest: dict) -> None:
    print(f"[{manifest['benchmark']}] evolve={manifest['counts']['evolve']} test={manifest['counts']['test']} "
          f"(groups evolve={manifest['groups']['evolve']} test={manifest['groups']['test']})")
    strata = sorted(set(manifest["per_stratum"]["evolve"]) | set(manifest["per_stratum"]["test"]))
    for s in strata:
        print(f"  {s:40s} evolve={manifest['per_stratum']['evolve'].get(s, 0):4d}  test={manifest['per_stratum']['test'].get(s, 0):4d}")
