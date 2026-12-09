"""Сравнить таблицы двух markdown-файлов по ячейкам (игнорируя ширину колонок)."""
import sys
from pathlib import Path


def rows(path: str) -> list[list[str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s.startswith("|") or set(s) <= set("|-: "):  # не таблица или строка-разделитель
            continue
        out.append([c.strip() for c in s.strip("|").split("|")])
    return out


a, b = rows(sys.argv[1]), rows(sys.argv[2])
print(f"строк: A={len(a)} C={len(b)}")
diffs = 0
for i, (ra, rb) in enumerate(zip(a, b)):
    if ra != rb:
        diffs += 1
        print(f"\nстрока {i}: {ra[0][:50]!r}")
        for j in range(max(len(ra), len(rb))):
            ca = ra[j] if j < len(ra) else "<нет>"
            cb = rb[j] if j < len(rb) else "<нет>"
            if ca != cb:
                print(f"  колонка {j}: A={ca[:40]!r}  C={cb[:40]!r}")
print(f"\nотличающихся строк: {diffs}")
