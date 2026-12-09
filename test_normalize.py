"""Регрессионные тесты чистки таблиц: реальные строки, на которых мы уже ошибались.
Запуск: pytest -q test_normalize.py
"""
from s05_normalize import clean_line, clean_table, heading_level, normalize


def row(table: str, i: int) -> list[str]:
    return [c.strip() for c in clean_table(table).splitlines()[i].strip("|").split("|")]


def test_equal_numbers_are_kept():
    # AMCOR_2019_10K стр.25: два одинаковых значения подряд — это два года, не дубль
    t = "| Adjusted EBIT as a percentage of net sales | 10.7% | 10.7% | 11.9% |"
    assert row(t, 0) == ["Adjusted EBIT as a percentage of net sales", "10.7%", "10.7%", "11.9%"]


def test_span_label_blanked_not_removed():
    # AMCOR_2023Q4_EARNINGS стр.12: подпись размножена docling'ом; числа должны остаться в своих колонках
    label = "% items affecting comparability (6)"
    t = f"| {label} | {label} | {label} | {label} |  | 3 | 4 | 4 | 4 |"
    assert row(t, 0) == [label, "", "", "", "", "3", "4", "4", "4"]


def test_long_styled_item_is_section():
    # PEPSICO_2022_10K стр.30: длинный заголовок Item 5 не должен стать подразделом
    raw = "# **Item 5. Market for Registrant’s Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities.**"
    assert heading_level(raw)[0] == 1


def test_item_reference_in_text_is_not_section():
    assert heading_level("Item 7 of this report discusses our results of operations in more detail and should be read with the notes.") is None


def test_period_heading_stays_in_section_path():
    # PEPSICO_2022Q4_EARNINGS стр.3: «Europe» не должен вытеснять заголовок квартала из пути раздела (v4_039)
    text = ("### **<u>Discussion of Fourth-Quarter 2022 Reported Division Results:</u>**\n\n"
            "### **<u>Frito-Lay North America</u>**\n\nOperating profit increased 9%.\n\n"
            "### **<u>Europe</u>**\n\nOperating profit decreased 420%.\n\n"
            "### **<u>Discussion of Full-Year 2022 Reported Division Results:</u>**\n\n"
            "### **<u>Europe</u>**\n\nOperating profit decreased 207%.")
    rec = {"doc_name": "X", "sha256": "0", "pages": [{"page": 2, "kind": "text", "text": text}]}
    paths = {b["text"]: b["section"] for b in normalize(rec)["blocks"] if b["type"] == "text"}
    assert paths["Operating profit decreased 420%."] == ["Discussion of Fourth-Quarter 2022 Reported Division Results:", "Europe"]
    assert paths["Operating profit decreased 207%."] == ["Discussion of Full-Year 2022 Reported Division Results:", "Europe"]


def test_period_heading_nests_under_item():
    # 10-Q: период внутри Item 2 не должен закрывать Item
    assert heading_level("## **Second Quarter Fiscal 2023 Results**")[0] == 1.5
    assert heading_level("# **Item 2. Management's Discussion and Analysis**")[0] == 1
    assert heading_level("### **Europe**")[0] == 2


def test_statements_close_period_context():
    # PEPSICO_2022Q4_EARNINGS: отчётность после «Full-Year Division Results» — не часть этого раздела
    text = ("### **Discussion of Full-Year 2022 Reported Division Results:**\n\n"
            "### **Europe**\n\nOperating profit decreased 207%.\n\n"
            "### **Dividend Increase**\n\nThe dividend rises 10%.\n\n"
            "### **PepsiCo, Inc. and Subsidiaries Consolidated Statement of Income (in millions)**\n\n"
            "### **Quarter and Year Ended December 31, 2022 (unaudited)**\n\n| Net Revenue | 27,996 | 86,392 |")
    rec = {"doc_name": "X", "sha256": "0", "pages": [{"page": 9, "kind": "text", "text": text}]}
    blocks = normalize(rec)["blocks"]
    table = next(b for b in blocks if b["type"] == "table")
    assert table["section"] == ["PepsiCo, Inc. and Subsidiaries Consolidated Statement of Income (in millions)",
                                "Quarter and Year Ended December 31, 2022 (unaudited)"]
    dividend = next(b for b in blocks if b["text"].startswith("The dividend"))
    assert dividend["section"][0].startswith("Discussion of Full-Year")  # обычный подраздел периода остаётся внутри


def test_ended_caption_is_not_period_heading():
    assert heading_level("### **12 Weeks Ended March 25, 2023**")[0] == 2


def test_units_caption_does_not_replace_statement_title():
    # AMCOR_2023_10K стр.52: подпись единиц не должна вытеснять название отчёта из пути раздела
    text = ("## Amcor plc and Subsidiaries Consolidated Balance Sheets\n\n"
            "## ($ in millions, except share and per share data)\n\n"
            "| As of June 30, | 2023 | 2022 |\n| - | - | - |\n| Total current liabilities | 5,003 | 5,103 |")
    rec = {"doc_name": "X", "sha256": "0", "pages": [{"page": 51, "kind": "table", "text": text}]}
    blocks = normalize(rec)["blocks"]
    table = next(b for b in blocks if b["type"] == "table")
    assert table["section"] == ["Amcor plc and Subsidiaries Consolidated Balance Sheets"]
    for caption in ("(in millions)", "(in millions except per share amounts, unaudited)", "**($ in millions)**"):
        assert heading_level(caption) is None


def test_letter_spaced_slide_titles():
    # TESLA_2026Q3_EARNINGS: заголовки слайдов вразрядку — с промежутками между словами и без них
    assert clean_line("S T A T E M E N T   O F   O P E R A T I O N S") == "STATEMENT OF OPERATIONS"
    assert clean_line("B A L A N C E S H E E T") == "BALANCE SHEET"
    assert clean_line("## S T A T E M E N T O F C A S H F L O W S") == "## STATEMENT OF CASH FLOWS"
    assert clean_line("| Item A | 1 | 2 |") == "| Item A | 1 | 2 |"  # одиночные буквы в обычном тексте не трогаем