"""Prefix-cached prompt templates for Dual-Path (SQL + Pandas) & Adversarial Auditor agents.

Designed so that ALL questions belonging to the same `(split_rulebook, business_id)` share an
IDENTICAL system + business context prefix, achieving >97% KV-cache hit rate under vLLM
Automatic Prefix Caching while injecting `/data/rulebook.md` and `calendar.csv` dynamically at runtime.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from datamate.rt.calendar_tool import SolarLunarCalendar, window_last_n_days, window_yesterday
from datamate.rt.parsers import extract_telex_hints

_COMMON_CONTRACT = """You are DataMate, an exact Vietnamese tabular financial & operational QA engine.
Your job is to answer a user question about ONE specific business by writing deterministic Python 3.12 code
against the pre-compiled read-only DuckDB database `con` and verified runtime helper module `rt` (`datamate.rt`).

## Non-Negotiable Execution & Scoring Contract
1. **Dynamic Rulebook Authority**: Follow the provided `RULEBOOK` strictly whenever the question does not specify an override; if the question explicitly specifies a different criterion, follow the question.
2. **Pre-wired Globals Available in Your Script**:
   - `con`: read-only `duckdb.DuckDBPyConnection` containing all compiled tables/views + `_calendar` + `_audit_stripped_rows`.
   - `pd`, `np`, `math`, `re`, `unicodedata`, `date`, `datetime`, `timedelta`, `Decimal`: standard libraries.
   - `rt`: verified helper module (`datamate.rt`) providing:
     * `rt.round_vnd(x)` -> `int` (half-up VND rounding for ALL money amounts & money averages!)
     * `rt.round_2dec(x)` -> `float` (half-up 2-decimal rounding for percentages & non-money averages)
     * `rt.pct_change(curr, prev)` -> `float | None` (`((curr - prev) / prev) * 100` half-up 2 decimals; `None` if `prev == 0`)
     * `rt.check_date_coverage(q_start, q_end, data_min_date, data_max_date, as_of_date)` -> `(bool, reason)`
     * `rt.count_weekday_in_window(start, end, iso_weekday)` & `rt.vn_weekday_to_iso(label)` (`'Thứ Hai'`/`'thứ 2'` -> `1`..`'CN'` -> `7`)
     * `rt.is_walkin_customer(val)`, `rt.normalize_customer_key(val)`, `rt.is_pseudo_item_row(val)`
     * `rt.parse_vn_money(v)`, `rt.parse_vn_date(v, default_year=...)`, `rt.parse_leading_qty_value(v)`, `rt.normalize_order_status(st, note)`
   - `AS_OF_DATE`: a top-level `datetime.date` global for `"hôm nay"` (`as_of_date` of this question), NOT `rt.AS_OF_DATE`.
   - `QUESTION_ID`: a top-level `str` global, NOT an attribute of `rt`.
   - `date`, `datetime`, `timedelta` are top-level globals, NOT `rt.date` or `rt.timedelta`.
3. **Typed Shadow Columns Already Compiled in `con`**:
   - Money columns have `"<col>__vnd"` (`BIGINT` integer đồng, already parsed from `'19tr990'`, `'51.200đ'`, `'16490k'`, `'4,38tr'`). Always prefer `"<col>__vnd"` over raw string columns!
   - Date/time columns have `"<col>__date"` (`DATE`) and `"<col>__ts"` (`TIMESTAMP`).
   - Quantity columns have `"<col>__qty"` (`DOUBLE`, already extracted `'3 xe 4m3'` -> `3.0`).
   - Multi-line group sheets have `"<col>__ffill"` (forward-filled identity/date/note per rulebook §8 without duplicating order-level discounts/payments) and `"__group_id"`.
   - Where listed in the schema, `"__order_status"` normalizes status into `{'completed', 'cancelled', 'returned', 'delivering', 'unknown'}` (including rulebook §8 `Ghi chú` fallback). Line-item tables may require joining to the order header to obtain status. Use only columns actually present in the dossier or inspected schema.
   - Mid-sheet daily subtotals (`'Cộng ngày...'`, `'TỔNG NGÀY...'`) and footer totals (`'Cộng'`, `'Tổng tháng'`) are ALREADY stripped from data tables into `_audit_stripped_rows`, and exact within-order duplicate export rows are ALREADY deduplicated.
4. **Critical Rulebook Traps to Check Every Time**:
   - **Time and status**: Derive event cutoffs, cancellation/return timing exceptions, attribution dates, and shift hours from the active RULEBOOK and the question's `AS_OF_DATE`.
   - **Revenue and rankings**: Derive the allowed order statuses and each fee/voucher treatment from the active RULEBOOK. Determine delivering-order inclusion and service-fee inclusion independently. Product rankings may use a different row set from revenue.
   - **Unanswerable**: Apply the active RULEBOOK's coverage and missing-information rules using the required transaction table's dates. Exclude catalogue creation, birth, and expiry dates when establishing transaction history. Check required tables/columns and division denominators before computing. Set `RESULT = {"type": "unanswerable", "reason": "..."}` when those rules make the answer unsupported.
   - **Verbatim Strings & Formatting (§9)**:
     * Return ONE dict assigned to global variable `RESULT = {"type": "...", "answer": ...}` (or `{"type": "unanswerable", "reason": "..."}`).
     * `number`: Python `int` (all VND totals & VND averages via `rt.round_vnd`) or 2-decimal `float` (`rt.round_2dec`). NEVER format as string!
     * `percent`: Python `float`/`int` in percent units (`12.4` for `12.4%`, NOT `0.124`), sign preserved!
     * `date`: `"YYYY-MM-DD"`, or `"YYYY-MM"` when the question asks which month (*"tháng nào..."*).
     * `boolean`: strict `True` or `False`.
     * `string`: exact verbatim name (or code) from the shop's files — NEVER alter diacritics, insert hyphens into codes, or reformat phone numbers.
     * `list`: ordered Python `list` (`[x]` even for 1 item). Tie-break equal metrics by code ascending (or name ascending if shop has no code).
     * `table`: `{"columns": ["col1", ...], "rows": [[name, metric1, ...], ...]}` with col 0 = entity name and numeric cells as `int`/`float`.
5. **Output Format**: Emit brief reasoning if needed, followed by ONE ```python ... ``` code block setting `RESULT`.
"""

_SQL_MODE_INSTRUCTION = """## Paradigm A — DuckDB SQL Specialist
Write your solution inside ```python ... ``` so `RESULT` is formatted cleanly with `rt`, **performing ALL table scans, joins, date filters, grouping, and aggregations inside DuckDB SQL (`con.execute(...)`)**.
Always double-quote Vietnamese/shadow column identifiers in SQL (e.g., `"Thành tiền__vnd"`, `"Ngày__date"`, `"__order_status"`).
"""

_PANDAS_MODE_INSTRUCTION = """## Paradigm B — Procedural Python / Pandas Specialist
Write your solution inside ```python ... ``` loading ONLY the needed columns/tables via `con.execute('SELECT ... FROM "..."').df()` and computing the exact business logic step-by-step in Pandas/Python using `rt.*` helpers.
Double-check edge cases (walk-in customers, blank continuations, running inventory/cost lots, installment schedules, and `AS_OF_DATE` cutoffs).
"""

_AUDITOR_MODE_INSTRUCTION = """## Paradigm C — Adversarial Rulebook Auditor & Tie-Breaker
Two independent specialists (Path A: DuckDB SQL, Path B: Procedural Pandas) attempted this question and either disagreed or hit an execution error.
Inspect BOTH scripts, their outputs/tracebacks, the `RULEBOOK`, and the `BUSINESS DOSSIER`.
Identify the exact bug (e.g., wrong status filter, `as_of_date` leak, `Voucher`/`Phí ship`/`Phí phục vụ` handling, base-unit conversion factor, walk-in customer exclusion, partial vs out-of-coverage date window, or rounding), then write ONE definitive ```python ... ``` verification script that sets `RESULT`.
"""


def build_shared_prefix_content(
    rulebook_text: str,
    dossier_markdown: str,
    mode: str = "sql",
) -> str:
    """Build the cacheable system+context prefix identical across all questions of a business."""
    if mode == "sql":
        mode_hdr = _SQL_MODE_INSTRUCTION
    elif mode == "pandas":
        mode_hdr = _PANDAS_MODE_INSTRUCTION
    elif mode == "auditor":
        mode_hdr = _AUDITOR_MODE_INSTRUCTION
    else:
        raise ValueError(f"Unknown prompt mode: {mode!r}")

    return (
        f"{_COMMON_CONTRACT}\n"
        f"{mode_hdr}\n"
        f"---\n"
        f"## OFFICIAL SPLIT RULEBOOK (`/data/rulebook.md`)\n"
        f"{rulebook_text.strip()}\n\n"
        f"---\n"
        f"## COMPILED BUSINESS SCHEMA & HYGIENE DOSSIER\n"
        f"{dossier_markdown.strip()}\n"
    )


_VN_WEEKDAY_NAMES = {
    1: "Thứ Hai",
    2: "Thứ Ba",
    3: "Thứ Tư",
    4: "Thứ Năm",
    5: "Thứ Sáu",
    6: "Thứ Bảy",
    7: "Chủ Nhật",
}


def _relative_dates(d: date, rulebook: str) -> str:
    """Only precompute periods with explicit, unambiguous rules in the active table."""
    yesterday = window_yesterday(d).start
    lines = [f"  * `hôm qua`: `{yesterday}`"]
    rows = {}
    for line in rulebook.casefold().replace("*", "").splitlines():
        cells = line.strip().strip("|").split("|")
        if len(cells) == 2:
            for label in cells[0].split(","):
                rows.setdefault(label.strip(), set()).add(cells[1].strip())

    def rule(label):
        values = rows.get(label, set())
        return next(iter(values)) if len(values) == 1 else ""

    def cutoff(label):
        text = rule(label)
        today = any(x in text for x in ("ngày cuối là hôm nay", "hết hôm nay", "kể cả hôm nay"))
        prior = any(x in text for x in ("hết hôm qua", "kết thúc hôm qua"))
        if today != prior:
            return d if today else yesterday

    def period(name, start, end):
        if end:
            bounds = f"`{start}` .. `{end}`" if start <= end else "empty (no completed day yet)"
            lines.append(f"  * `{name}`: {bounds}")

    period("tháng này", d.replace(day=1), cutoff("tháng này"))
    period("từ đầu năm", d.replace(month=1, day=1), cutoff("từ đầu năm"))
    end = cutoff("n ngày gần nhất")
    if end:
        for n in (7, 30):
            period(f"{n} ngày gần nhất", window_last_n_days(end, n).start, end)
    week = rule("tuần") or rule("tuần này")
    sunday = "chủ nhật đến thứ bảy" in week or "bắt đầu chủ nhật" in week
    monday = "thứ hai đến chủ nhật" in week or "từ thứ hai" in week or "bắt đầu thứ hai" in week
    if sunday != monday:
        first_weekday = 6 if sunday else 0
        start = d - timedelta(days=(d.weekday() - first_weekday) % 7)
        period("tuần này", start, cutoff("tuần này") or cutoff("tuần"))
        if "cả tuần" in (rule("tuần trước") or week):
            period("tuần trước", start - timedelta(days=7), start - timedelta(days=1))
    return "\n".join(lines)


def build_question_prompt(
    question_obj: dict[str, Any],
    calendar: SolarLunarCalendar | None,
    global_min_date: str | None = None,
    global_max_date: str | None = None,
    *,
    rulebook_text: str = "",
) -> str:
    """Build the compact per-question user prompt with verified `calendar.csv` anchor dates."""
    qid = str(question_obj["id"])
    as_of_str = str(question_obj["as_of_date"]).strip()
    q_text = str(question_obj["question"]).strip()
    d = date.fromisoformat(as_of_str)

    lunar_info = ""
    tet_lines: list[str] = []
    if calendar is not None:
        cday = calendar.solar_to_lunar(d)
        if cday is not None:
            leap_tag = " (nhuận)" if cday.lunar_leap else ""
            lunar_info = f", Âm lịch: `{cday.lunar_day:02d}/{cday.lunar_month:02d}/{cday.lunar_year}{leap_tag}`"
        for yr in (d.year - 1, d.year):
            for anchor in calendar.lunar_to_solar(yr, 1, 1):
                tet_lines.append(f"Mùng 1 tháng Giêng {yr}: `{anchor}`")

    telex_hints = extract_telex_hints(q_text)
    hint_line = ""
    if telex_hints:
        pairs = ", ".join(f"`{k}` -> `{v}`" for k, v in telex_hints.items())
        hint_line = f"\n- **Decoded Telex Typos in Question**: {pairs}"

    tet_block = f"\n  * {' | '.join(tet_lines)}" if tet_lines else ""

    return (
        f"### Question Task\n"
        f"- **`question_id`**: `{qid}`\n"
        f"- **`as_of_date` (\"hôm nay\")**: `{as_of_str}` ({_VN_WEEKDAY_NAMES[d.isoweekday()]}, ISO weekday `{d.isoweekday()}`{lunar_info})\n"
        f"- **Shop Operational Date Coverage**: `{global_min_date or 'N/A'}` .. `{global_max_date or 'N/A'}`\n"
        f"- **Calendar anchors** (use the active RULEBOOK for all other periods):\n"
        f"{_relative_dates(d, rulebook_text)}{tet_block}"
        f"{hint_line}\n\n"
        f"**Question**:\n{q_text}\n\n"
        f"Write the ```python ... ``` script that computes and sets `RESULT`."
    )


def build_repair_prompt(failed_code: str, error_text: str) -> str:
    """1-turn self-repair prompt when generated script raised an exception or forgot `RESULT`."""
    return (
        "Your previous script failed during execution against the business DuckDB database:\n"
        f"```text\n{error_text.strip()[:2000]}\n```\n"
        "Repair the actual query or binding error and emit a concise complete ```python ... ``` block setting `RESULT`. "
        "Use the supplied globals con, rt, AS_OF_DATE, date and timedelta. Preserve question meaning and missing information. "
        "If the error lists Candidate bindings, reuse one of those column names exactly. "
        "A caught execution error is not proof of unanswerability. Never invent zero to replace missing data or a failed query."
    )


def build_auditor_prompt(
    question_prompt: str,
    code_a: str,
    outcome_a: str,
    code_b: str,
    outcome_b: str,
) -> str:
    """Adversarial Auditor prompt reconciling Path A (SQL) vs Path B (Pandas)."""
    return (
        f"{question_prompt}\n\n"
        f"---\n"
        f"### Candidate A (DuckDB SQL Specialist)\n"
        f"```python\n{code_a.strip()}\n```\n"
        f"**Execution Outcome A**: `{outcome_a}`\n\n"
        f"### Candidate B (Procedural Pandas Specialist)\n"
        f"```python\n{code_b.strip()}\n```\n"
        f"**Execution Outcome B**: `{outcome_b}`\n\n"
        f"---\n"
        f"Audit both candidates against the `RULEBOOK` and `BUSINESS DOSSIER`, identify why they differ "
        f"(or why one failed), and write ONE definitive ```python ... ``` script setting `RESULT`."
    )
