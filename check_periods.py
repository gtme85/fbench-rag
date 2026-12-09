"""Перед переиндексацией: посмотреть глазами, где в пути раздела появился заголовок-период.
Ничего не пишет в Qdrant и не тратит денег (парсинг из кеша, без эмбеддингов).

  python check_periods.py                       # сводка по всем документам
  python check_periods.py PEPSICO_2022Q4_EARNINGS   # + все пути разделов с периодом в этом документе
"""
import sys
from collections import Counter

import s07_index
from s05_normalize import PERIOD_RX

detail = sys.argv[1] if len(sys.argv) > 1 else None
print(f"{'документ':40} {'чанков':>7} {'с периодом':>11}")
for pdf in sorted(s07_index.RAW.glob("*.pdf")):
    _, chunks = s07_index.build_chunks(pdf)
    with_period = [c for c in chunks if any(PERIOD_RX.search(s) for s in c["section"])]
    print(f"{pdf.stem:40} {len(chunks):7} {len(with_period):11}")
    if pdf.stem == detail:
        for path, n in Counter(" › ".join(c["section"]) for c in with_period).items():
            print(f"      {n:3} × {path[:150]}")