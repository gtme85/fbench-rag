"""Этап 2а: посмотреть на сырой разобранный документ перед тем, как писать чистку и чанкинг.

  python s04_inspect.py                       # сводка по всем документам в кеше
  python s04_inspect.py PEPSICO_2022_10K      # + out/view/PEPSICO_2022_10K.md и список заголовков

Ничего не меняет в кеше — только читает out/parsed/*.json.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

CACHE = Path("out/parsed")
VIEW = Path("out/view")

# кандидаты в мусор: проверяем, сколько их и у какого парсера
JUNK = {
    "toc_link": re.compile(r"^\s*(<u>)?Table of Contents(</u>)?\s*$", re.M),
    "page_num": re.compile(r"^\s*\d{1,3}\s*$", re.M),
    "br": re.compile(r"<br>"),
    "bold": re.compile(r"\*\*"),
    "html_tag": re.compile(r"</?(sup|sub|mark|u)>"),
    "image": re.compile(r"<!-- image -->"),
}
HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)


def load_all() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(CACHE.glob("*.json"))]


def summary(records: list[dict]) -> None:
    print(f"В кеше документов: {len(records)}\n")
    junk = {name: Counter() for name in JUNK}
    pages_by_parser = Counter()
    for r in records:
        for p in r["pages"]:
            pages_by_parser[p["parser"]] += 1
            for name, rx in JUNK.items():
                junk[name][p["parser"]] += len(rx.findall(p["text"]))
    parsers = sorted(pages_by_parser)
    print(f"{'':12}" + "".join(f"{p:>22}" for p in parsers))
    print(f"{'страниц':12}" + "".join(f"{pages_by_parser[p]:>22}" for p in parsers))
    for name in JUNK:
        print(f"{name:12}" + "".join(f"{junk[name][p]:>22}" for p in parsers))


def dump(record: dict) -> None:
    VIEW.mkdir(parents=True, exist_ok=True)
    out = VIEW / f"{record['doc_name']}.md"
    parts = []
    for p in record["pages"]:
        parts.append(f"\n\n<!-- ===== page {p['page']} (стр. {p['page'] + 1}) | {p['kind']} | {p['parser']} ===== -->\n")
        parts.append(p["text"])
    out.write_text("".join(parts), encoding="utf-8")
    print(f"\nСклеенный документ: {out}")

    print(f"\nЗаголовки (первые 60) — {record['doc_name']}:")
    shown = 0
    for p in record["pages"]:
        if p["kind"].startswith("exhibit"):
            continue
        for hashes, title in HEADING.findall(p["text"]):
            print(f"  стр.{p['page'] + 1:>4} {p['parser']:12} {hashes:6} {title.strip()[:70]}")
            shown += 1
            if shown >= 60:
                return


def main() -> None:
    records = load_all()
    if not records:
        sys.exit("Кеш пуст — сначала s03_parse.py")
    summary(records)
    for name in sys.argv[1:]:
        match = [r for r in records if r["doc_name"] == name]
        if not match:
            print(f"\n{name}: ещё не в кеше (парсинг идёт?)")
            continue
        dump(match[0])


if __name__ == "__main__":
    main()