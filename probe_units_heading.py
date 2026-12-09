"""Диагностика: заголовок вида «($ in millions, ...)» вместо названия отчёта.

  python probe_units_heading.py AMCOR_2023_10K 52
1) сырые первые строки страницы из кеша парсинга — как выглядит настоящее название отчёта;
2) по всему индексу: сколько чанков, у которых последний элемент пути раздела — подпись единиц измерения.
"""
import glob
import json
import re
import sys
from collections import Counter

import s07_index

doc, page = sys.argv[1], int(sys.argv[2]) - 1
UNITS = re.compile(r"^\(?\$?\s*in (millions|thousands|billions)|^\(\$ in|^\(in (millions|thousands)", re.I)

for f in glob.glob("out/parsed/*.json"):
    rec = json.load(open(f, encoding="utf-8"))
    if rec["doc_name"] == doc:
        p = next(x for x in rec["pages"] if x["page"] == page)
        print(f"Стр.{page + 1}, parser={p['parser']}, kind={p['kind']} — первые непустые строки:")
        for line in [l for l in p["text"].splitlines() if l.strip()][:8]:
            print("   ", line[:140])

client = s07_index.get_client()
total, hit, by_doc, examples = 0, 0, Counter(), Counter()
offset = None
while True:
    pts, offset = client.scroll(s07_index.COLLECTION, limit=2000, offset=offset,
                                with_payload=["doc_name", "section"], with_vectors=False)
    for p in pts:
        total += 1
        sec = p.payload["section"]
        if sec and UNITS.search(sec[-1].strip()):
            hit += 1
            by_doc[p.payload["doc_name"]] += 1
            examples[sec[-1][:70]] += 1
    if offset is None:
        break
print(f"\nЧанков с подписью единиц вместо названия раздела: {hit} из {total}")
for d, n in by_doc.most_common(10):
    print(f"   {n:4}  {d}")
print("Самые частые такие «заголовки»:")
for t, n in examples.most_common(5):
    print(f"   {n:4}  {t}")