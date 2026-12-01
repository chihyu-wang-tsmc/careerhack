"""Validate CareerHack eval files against the schemas in careerhack_eval/schema/.

    python careerhack_eval/validate.py items careerhack_eval/data/*/evolve.jsonl careerhack_eval/data/*/test*.jsonl
    python careerhack_eval/validate.py predictions runs/x/test.predictions.jsonl
    python careerhack_eval/validate.py feedback runs/x/evolve.feedback.jsonl

Needs `pip install jsonschema`. For item files, *.public.jsonl must not contain `reference`; every other
item file must.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCHEMA_DIR, read_jsonl, validate_items  # noqa: E402

SCHEMAS = {"predictions": "prediction.schema.json", "feedback": "feedback.schema.json"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["items", "predictions", "feedback"])
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    try:
        import jsonschema
    except ImportError:
        raise SystemExit("pip install jsonschema")

    bad = 0
    for path in args.files:
        rows = read_jsonl(path)
        if args.kind == "items":
            public = path.endswith(".public.jsonl")
            errors = validate_items(rows, require_reference=not public)
            if public:
                errors += [f"{r['id']}: public file must not contain reference" for r in rows if "reference" in r]
        else:
            v = jsonschema.Draft202012Validator(json.loads((SCHEMA_DIR / SCHEMAS[args.kind]).read_text(encoding="utf-8")))
            errors = [f"line {i}: {'/'.join(map(str, e.path))}: {e.message}" for i, r in enumerate(rows, 1) for e in v.iter_errors(r)]
        bad += bool(errors)
        print(f"{'OK  ' if not errors else 'FAIL'} {path} ({len(rows)} rows{', ' + str(len(errors)) + ' errors' if errors else ''})")
        for e in errors[:10]:
            print("     ", e)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
