"""Measures the new refusal signal (s18 answered: full / partial / none) on the live-test answers.

Compares: old refusal flag (from checks.jsonl) vs new answered verdict vs manual labels from the live-test review.
  python live_answered.py > live_answered.log
"""
import json
from pathlib import Path

from s18_reference_free import answered

APP = Path("out/app")
# manual review (Dec 4): answers that did NOT give what was asked
MISSED = {"a4da28a6f6": "оп. прибыль: Q1/Q2 «нет» (до скелета)",
          "e81f97eeae": "оп. прибыль: только Q1 (до скелета)",
          "1a95086f99": "капекс Q3 «по 10-Q»: полугодие не найдено"}
TRUE_REFUSAL = {"74e89470b6": "Cybercab: данных действительно нет"}


def main():
    rows = [json.loads(l) for l in (APP / "answers.jsonl").open(encoding="utf-8")]
    old = {}
    for l in (APP / "checks.jsonl").open(encoding="utf-8"):
        c = json.loads(l)
        old[c["id"]] = c.get("refusal")
    stats = {"old_hit": 0, "new_hit": 0, "old_noise": 0, "new_noise": 0}
    for r in rows:
        if "tesla" not in json.dumps(r.get("analysis", {}), ensure_ascii=False).lower():
            continue
        new = answered(r["question"], r["answer"])
        label = "MISSED" if r["id"] in MISSED else "REFUSAL_OK" if r["id"] in TRUE_REFUSAL else "ok"
        o, n = bool(old.get(r["id"])), new != "full"
        if label == "MISSED":
            stats["old_hit"] += o; stats["new_hit"] += n
        elif label == "ok":
            stats["old_noise"] += o; stats["new_noise"] += n
        print(f"{r['id']}  old={'R' if o else '-'}  new={new:7}  {label:10}  {r['question'][:70]}")
    print(f"\nПропущенные ответы ({len(MISSED)}): старый флаг поймал {stats['old_hit']}, новый {stats['new_hit']}")
    print(f"Шум на верных ответах: старый флаг {stats['old_noise']}, новый {stats['new_noise']}")


if __name__ == "__main__":
    main()