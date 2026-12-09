"""Live test review: joins out/app/answers.jsonl, feedback.jsonl, checks.jsonl by answer id.

Usage: python review_live.py [--company Tesla] > live_review.log
Field names are read defensively; if something prints as None, the first record's keys are shown at the top.
"""
import argparse
import json
from pathlib import Path

APP = Path("out/app")


def load(name):
    p = APP / name
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def rid(r):
    return r.get("id") or r.get("answer_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--company", default="Tesla")
    args = ap.parse_args()

    answers, feedback, checks = load("answers.jsonl"), load("feedback.jsonl"), load("checks.jsonl")
    for name, rows in (("answers", answers), ("feedback", feedback), ("checks", checks)):
        print(f"{name}: {len(rows)} rows; keys: {sorted(rows[0].keys()) if rows else '-'}")
    print()

    fb = {}
    for r in feedback:  # last rating wins
        fb[rid(r)] = r
    ck = {}
    for r in checks:
        ck[rid(r)] = r

    n = 0
    for a in answers:
        analysis = a.get("analysis") or {}
        if args.company and args.company.lower() not in json.dumps(analysis, ensure_ascii=False).lower() \
                and args.company.lower() not in a.get("question", "").lower():
            continue
        n += 1
        i = rid(a)
        f, c = fb.get(i, {}), ck.get(i, {})
        res = c.get("result", c)
        print("=" * 100)
        print(f"#{n} id={i}  {a.get('seconds')} s  ${a.get('cost')}")
        print("Q:", a.get("question"))
        print("subs:", a.get("sub_questions"))
        print("A:", (a.get("answer") or "").replace("\n", " ")[:700])
        print("sources:", [(s.get("doc_name"), s.get("pages") or s.get("page")) for s in a.get("sources", [])])
        print(f"rating: {f.get('rating')}  comment: {f.get('comment')}")
        print(f"check: score={res.get('score')} unsupported={res.get('unsupported')} "
              f"contradicted={res.get('contradicted')} refusal={res.get('refusal')} false_refusal={res.get('false_refusal')}")
    print(f"\nВсего ответов по {args.company}: {n}")


if __name__ == "__main__":
    main()