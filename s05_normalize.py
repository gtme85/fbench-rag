"""Этап 2б: нормализация вывода трёх парсеров + путь раздела для каждого блока.

Вход:  out/parsed/<sha256>.json      (сырой вывод s03, не меняется)
Выход: out/normalized/<sha256>.json  {doc_name, sha256, blocks: [{page, section, type, text}]}
  type: heading | text | table ;  section: ["PART II", "Item 7. ...", "Results of Operations", ...]

  python s05_normalize.py                    # все документы из кеша
  python s05_normalize.py AMCOR_2019_10K     # один + печать структуры разделов
Быстро (секунды) и идемпотентно: можно менять правила и перезапускать сколько угодно.
"""
import json
import re
import sys
from pathlib import Path

import wordninja

PARSED = Path("out/parsed")
NORM = Path("out/normalized")

# ---------- чистка ----------
INLINE_JUNK = [
    (re.compile(r"</?(u|mark|sup|sub|b|i|em|strong)>"), ""),
    (re.compile(r"<br\s*/?>"), " "),
    (re.compile(r"<!-- image -->"), ""),
    (re.compile(r"\*\*|__"), ""),
    (re.compile(r"(?<![\w])_(?=\S)|(?<=\S)_(?![\w])"), ""),  # _курсив_, но не snake_case
]
LINE_JUNK = re.compile(r"^\s*(Table of Contents|\d{1,3}|Page \d+( of \d+)?)\s*$", re.I)


# Заголовки слайдов набраны вразрядку: «S T A T E M E N T   O F   O P E R A T I O N S», а иногда и без
# промежутков между словами: «B A L A N C E S H E E T». Такой заголовок не находят ни BM25, ни эмбеддинги
# (Tesla Q3 2026 update: таблица всех кварталов не попала в выдачу). Склеиваем буквы; где границы слов
# потеряны — восстанавливаем их по частотному словарю (wordninja).
SPACED_RX = re.compile(r"(?<![A-Za-z])(?:[A-Za-z] {1,8}){3,}[A-Za-z](?![A-Za-z])")


def _unspace(m: re.Match) -> str:
    words = []
    for group in re.split(r" {2,}", m.group(0)):  # 2+ пробела = граница слова, если она сохранилась
        joined = group.replace(" ", "")
        words += wordninja.split(joined.lower()) if len(joined) > 3 else [joined.lower()]
    out = " ".join(words)
    return out.upper() if m.group(0).replace(" ", "").isupper() else out


def unspace(line: str) -> str:
    return SPACED_RX.sub(_unspace, line)


def clean_line(line: str) -> str:
    line = unspace(line)
    for rx, repl in INLINE_JUNK:
        line = rx.sub(repl, line)
    return re.sub(r"[ \t]+", " ", line).strip()


# ---------- структура ----------
PART = re.compile(r"^(?:#+\s*)?PART\s+([IVX]+)\b\.?\s*(.*)$", re.I)
ITEM = re.compile(r"^(?:#+\s*)?Item\s+(\d+[A-C]?(?:\.\d+)?)\.?\s*[-–—:.]?\s*(.*)$", re.I)
MD_HEADING = re.compile(r"^#{1,6}\s+(.+)$")
BOLD_LINE = re.compile(r"^\*\*(.+?)\*\*\s*$")           # строка целиком жирная
BOLD_ITALIC = re.compile(r"^\*\*_.+_\*\*\s*$")          # жирный курсив — уровнем ниже
MAX_HEADING_LEN = 160
# Заголовок-ПЕРИОД («Discussion of Fourth-Quarter 2022 Results», «Full-Year Highlights», «Six Months Ended ...»).
# В пресс-релизах он оформлен так же, как подзаголовки подразделений (### **Europe**), и раньше Europe его
# ЗАМЕЩАЛ: путь раздела терял квартал, цифра за Q4 выглядела годовой (v4_039). Уровень 1.5 = ниже Item, выше
# подразделов: подзаголовки вкладываются в период, следующий период или Item его закрывают.
PERIOD_RX = re.compile(r"\b(?:first|second|third|fourth|1st|2nd|3rd|4th)[- ]quarter\b|\bfull[- ]year\b|"
                       r"\byear[- ]to[- ]date\b|\b(?:three|six|nine|twelve)[- ]months?\b|\b\d{1,2}[- ]weeks?\b|"
                       r"\bQ[1-4]\b", re.I)
PERIOD_LEVEL = 1.5
# Подпись единиц «($ in millions, except per share data)» под названием отчёта оформлена так же (## ...), и раньше
# она ЗАМЕЩАЛА «Consolidated Balance Sheets» в пути раздела: баланс 10-K не находился ни векторами, ни BM25
# (FinanceBench, quick ratio Amcor). Это не заголовок — остаётся строкой текста внутри чанка.
UNITS_RX = re.compile(r"^\(?\s*(?:\$|u\.s\.\s*\$|dollars)?\s*in\s+(?:millions|thousands|billions)\b", re.I)
ENDED_RX = re.compile(r"\bended\b", re.I)  # «Quarter and Year Ended ...», «12 Weeks Ended» — подпись таблицы, не период-раздел
# Заголовок, который начинает НОВУЮ часть пресс-релиза (отчётность, сверки non-GAAP, глоссарий, оговорки, прогноз):
# закрывает активный период. Иначе «Full-Year Division Results» становился родителем всего хвоста документа,
# включая Statement of Income с колонками за квартал И год.
RESET_RX = re.compile(r"consolidated|condensed|statements? of|balance sheets?|non-gaap|reconciliation|glossary|"
                      r"cautionary|forward-looking|guidance|outlook|supplemental", re.I)


def is_period(text: str) -> bool:
    return bool(PERIOD_RX.search(text)) and not ENDED_RX.search(text)


def heading_level(raw: str) -> tuple[float, str] | None:
    """Уровень заголовка по СМЫСЛУ строки, а не по числу '#'.
    0 = PART, 1 = Item, 1.5 = период, 2 = подраздел, 3 = под-подраздел. None — не заголовок."""
    s = raw.strip()
    if not s or s.startswith("|") or len(s) > MAX_HEADING_LEN:
        return None
    text = clean_line(s).lstrip("#").strip()
    if UNITS_RX.match(text.strip("*_ ")):
        return None
    if m := PART.match(text):
        return 0, f"PART {m.group(1).upper()}" + (f" {m.group(2).strip(' -–—')}" if m.group(2).strip(" -–—") else "")
    styled = s.startswith(("#", "**"))  # оформлен как заголовок -> длинное название Item допустимо
    if (m := ITEM.match(text)) and (styled or len(text) < 100):
        return 1, f"Item {m.group(1)}. {m.group(2).strip(' -–—')}".strip()
    if BOLD_ITALIC.match(s):
        return (PERIOD_LEVEL if is_period(text) else 3), text
    if MD_HEADING.match(s) or BOLD_LINE.match(s):
        if len(text) <= 2:
            return None
        return (PERIOD_LEVEL if is_period(text) else 2), text
    return None


def is_toc_page(text: str) -> bool:
    lines = [clean_line(x).strip("| ") for x in text.splitlines()]
    return sum(bool(ITEM.match(x)) for x in lines) >= 5


def split_blocks(text: str) -> list[tuple[str, str]]:
    """Страница -> [(type, raw)]: таблица = подряд идущие строки '|...|', текст = абзац до пустой строки."""
    blocks, buf, kind = [], [], None

    def flush():
        nonlocal buf, kind
        if buf:
            blocks.append((kind, "\n".join(buf)))
        buf, kind = [], None

    for line in text.splitlines():
        is_table = line.strip().startswith("|")
        if not line.strip():
            if kind != "table":
                flush()
            continue
        if heading_level(line) is not None:
            flush()
            blocks.append(("heading", line))
            continue
        if kind and (kind == "table") != is_table:
            flush()
        kind = "table" if is_table else "text"
        buf.append(line)
    flush()
    return blocks


def clean_table(raw: str) -> str:
    rows = []
    for line in raw.splitlines():
        if set(line.strip()) <= set("|-: "):
            rows.append("|---|")  # строка-разделитель: ширина не важна
            continue
        cells = [clean_line(c) for c in line.strip().strip("|").split("|")]
        # docling дублирует подпись объединённой ячейки в соседние колонки. Повтор ПОДПИСИ (текст из
        # первой колонки) заменяем пустой строкой — не удаляем, чтобы колонки не сдвинулись.
        # Числа не трогаем никогда: "10.7% | 10.7%" — это два настоящих значения.
        label = cells[0]
        if re.search(r"[A-Za-z]", label):
            cells = [label] + ["" if c == label else c for c in cells[1:]]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def normalize(record: dict) -> dict:
    section: list[str] = []  # текущий путь; живёт через границы страниц
    levels: list[int] = []
    blocks, toc_pages = [], []
    for p in record["pages"]:
        if p["kind"].startswith("exhibit"):
            # приложения: свой раздел; заголовок 'Exhibit N' если есть на странице
            m = re.search(r"^\s*(?:#+\s*)?(Exhibit\s+\d+(?:\.\d+)?)", p["text"], re.I | re.M)
            if m or not section or section[0] != "EXHIBITS":
                section, levels = ["EXHIBITS"] + ([m.group(1).title()] if m else []), [-1] + ([1] if m else [])
        elif is_toc_page(p["text"]):
            toc_pages.append(p["page"])
            continue
        for kind, raw in split_blocks(p["text"]):
            if kind == "heading":
                level, title = heading_level(raw)
                if PERIOD_LEVEL in levels and level > PERIOD_LEVEL and RESET_RX.search(title):
                    level = PERIOD_LEVEL  # новая часть документа: встаёт на место периода и закрывает его
                while levels and levels[-1] >= level:  # закрыть разделы того же или более глубокого уровня
                    levels.pop()
                    section.pop()
                section.append(title)
                levels.append(level)
                blocks.append({"page": p["page"], "section": list(section), "type": "heading", "text": title})
                continue
            text = clean_table(raw) if kind == "table" else " ".join(clean_line(x) for x in raw.splitlines())
            text = "\n".join(x for x in text.splitlines() if not LINE_JUNK.match(x)).strip()
            if text:
                blocks.append({"page": p["page"], "section": list(section), "type": kind, "text": text})
    return {"doc_name": record["doc_name"], "sha256": record["sha256"],
            "toc_pages": toc_pages, "blocks": blocks}


def show_outline(norm: dict) -> None:
    print(f"\n{norm['doc_name']}: блоков {len(norm['blocks'])}, оглавление на стр. {[p + 1 for p in norm['toc_pages']]}")
    seen = set()
    for b in norm["blocks"]:
        key = tuple(b["section"][:2])
        if b["section"] and b["section"][0] == "EXHIBITS":
            key = ("EXHIBITS",)
        if key and key not in seen:
            seen.add(key)
            print(f"  стр.{b['page'] + 1:>4}  {' › '.join(k[:60] for k in key)}")
    by_type = {}
    for b in norm["blocks"]:
        by_type[b["type"]] = by_type.get(b["type"], 0) + 1
    no_section = sum(1 for b in norm["blocks"] if not b["section"])
    print(f"  типы блоков: {by_type}; без раздела: {no_section}")


def main() -> None:
    NORM.mkdir(parents=True, exist_ok=True)
    wanted = set(sys.argv[1:])
    for path in sorted(PARSED.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        norm = normalize(record)
        (NORM / path.name).write_text(json.dumps(norm, ensure_ascii=False), encoding="utf-8")
        if record["doc_name"] in wanted:
            show_outline(norm)
    print(f"\nНормализовано: {len(list(NORM.glob('*.json')))} документов -> {NORM}/")


if __name__ == "__main__":
    main()