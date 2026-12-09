"""Применить ручные правки к тест-сету: rephrase -> новый текст вопроса, drop -> удалить вопрос.

  python apply_review.py --tag v4
Читает review_<tag>.jsonl (корень проекта), правит out/synth/testset_<tag>.jsonl.
Старая версия сохраняется рядом как testset_<tag>.orig.jsonl (только при первом запуске).
"""
import json
import shutil
import sys
from pathlib import Path

tag = sys.argv[sys.argv.index("--tag") + 1]
path = Path(f"out/synth/testset_{tag}.jsonl")
orig = path.with_suffix(".orig.jsonl")
if not orig.exists():
    shutil.copy(path, orig)

labels = {r["id"]: r for r in map(json.loads, Path(f"review_{tag}.jsonl").read_text(encoding="utf-8").splitlines()) if r}
rows, changed = [], []
for row in map(json.loads, orig.read_text(encoding="utf-8").splitlines()):
    lab = labels.get(row["id"])
    if lab and lab["label"] == "drop":
        changed.append(f"drop      {row['id']}")
        continue
    if lab and lab["label"] == "rephrase":
        row["question"] = lab["rewritten_question"]
        row["manual_fix"] = lab["reason"]
        changed.append(f"rephrase  {row['id']}: {row['question'][:100]}")
    rows.append(row)

path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print("\n".join(changed) or "правок нет")
print(f"{len(rows)} вопросов -> {path}")
