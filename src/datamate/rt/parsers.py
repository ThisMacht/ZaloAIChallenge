"""Deterministic Vietnamese dirty-data parsers & canonical normalizers.

Handles all 12 dirty-data traps discovered across train & public_test while remaining
strictly domain-agnostic for unseen Private Test businesses.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import math
import re
from typing import Any
import unicodedata

EXCEL_EPOCH = date(1899, 12, 30)

_EMPTY_TOKENS = frozenset({"", "-", "--", "—", "–", "n/a", "na", "null", "none", "nan", "#n/a"})

_UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "tỷ": Decimal("1000000000"),
    "tỉ": Decimal("1000000000"),
    "ty": Decimal("1000000000"),
    "triệu": Decimal("1000000"),
    "trieu": Decimal("1000000"),
    "tr": Decimal("1000000"),
    "củ": Decimal("1000000"),
    "cu": Decimal("1000000"),
    "nghìn": Decimal("1000"),
    "ngàn": Decimal("1000"),
    "nghin": Decimal("1000"),
    "ngan": Decimal("1000"),
    "k": Decimal("1000"),
}

_CURRENCY_RE = re.compile(
    r"^(?:vnđ|vnd|đồng|dong|đ|₫)\s*|\s*(?:vnđ|vnd|đồng|dong|đ|₫)$",
    re.IGNORECASE,
)
_INFIX_UNIT_RE = re.compile(
    r"^(\d+)\s*(tỷ|tỉ|ty|triệu|trieu|tr|củ|cu|nghìn|ngàn|nghin|ngan|k)\s*(\d+)$",
    re.IGNORECASE,
)
_SUFFIX_UNIT_RE = re.compile(
    r"^([\d.,\s]+?)\s*(tỷ|tỉ|ty|triệu|trieu|tr|củ|cu|nghìn|ngàn|nghin|ngan|k)$",
    re.IGNORECASE,
)
_SPACE_THOUSANDS_RE = re.compile(r"^[1-9]\d{0,2}(?: \d{3})+$")
_COMMA_THOUSANDS_RE = re.compile(r"^[1-9]\d{0,2}(?:,\d{3})+$")
_MULTI_DOT_THOUSANDS_RE = re.compile(r"^[1-9]\d{0,2}(?:\.\d{3}){2,}$")
_SINGLE_DOT_THOUSANDS_RE = re.compile(r"^[1-9]\d{0,2}\.\d{3}$")
_VN_PHONE_LIKE_RE = re.compile(r"^0\d{8,10}$")


def _clean_text(val: str) -> str:
    s = unicodedata.normalize("NFC", val)
    s = s.replace("\u00a0", " ").replace("\u202f", " ").replace("\ufeff", "")
    return s.strip()


def _parse_decimal_core(
    raw: Any,
    *,
    prefer_vn_thousands_dot: bool = False,
) -> Decimal | None:
    if raw is None or isinstance(raw, bool) or isinstance(raw, (date, datetime)):
        return None
    if isinstance(raw, int):
        return Decimal(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None
        return Decimal(str(raw))
    if not isinstance(raw, str):
        return None

    s = _clean_text(raw)
    if not s or s.lower() in _EMPTY_TOKENS:
        return None

    sign = 1
    if s.startswith("(") and s.endswith(")") and len(s) > 2:
        sign = -1
        s = s[1:-1].strip()

    # Strip currency at outer boundary before/after sign
    has_currency = False
    s_no_curr = _CURRENCY_RE.sub("", s).strip()
    if s_no_curr != s:
        has_currency = True
        s = s_no_curr

    if s and s[0] in "+-−–":
        if s[0] in "-−–":
            sign *= -1
        s = s[1:].strip()

    s_no_curr2 = _CURRENCY_RE.sub("", s).strip()
    if s_no_curr2 != s:
        has_currency = True
        s = s_no_curr2

    if not s:
        return None

    # Guard against 9-11 digit zero-prefixed Vietnamese phone numbers
    if _VN_PHONE_LIKE_RE.match(s):
        return None

    # 1. Infix unit pattern: e.g. '19tr990', '1tr440', '1tr050', '1tr5'
    m_infix = _INFIX_UNIT_RE.match(s)
    if m_infix:
        whole, unit, frac = m_infix.group(1), m_infix.group(2).lower(), m_infix.group(3)
        mult = _UNIT_MULTIPLIERS[unit]
        return sign * Decimal(f"{whole}.{frac}") * mult

    m_suffix = _SUFFIX_UNIT_RE.match(s)
    if m_suffix:
        num_part = re.sub(r"\s+", "", m_suffix.group(1))
        unit = m_suffix.group(2).lower()
        mult = _UNIT_MULTIPLIERS[unit]
        if "," in num_part and "." in num_part:
            if num_part.rfind(",") > num_part.rfind("."):
                num_part = num_part.replace(".", "").replace(",", ".")
            else:
                num_part = num_part.replace(",", "")
        elif "," in num_part:
            # With tr/k/tỷ suffix, comma is Vietnamese decimal ('1,008tr' = 1.008e6, '4,38tr' = 4.38e6)
            if num_part.count(",") == 1:
                num_part = num_part.replace(",", ".")
            else:
                num_part = num_part.replace(",", "")
        elif num_part.count(".") > 1:
            num_part = num_part.replace(".", "")
        try:
            return sign * Decimal(num_part) * mult
        except InvalidOperation:
            return None

    # 3. Plain / currency-marked numbers
    s_norm_space = re.sub(r"\s+", " ", s)
    if _SPACE_THOUSANDS_RE.match(s_norm_space):
        return sign * Decimal(s_norm_space.replace(" ", ""))

    # Reject internal spaces if not valid space-thousands
    if " " in s_norm_space:
        return None

    if "," in s and "." in s:
        if s.rfind(".") > s.rfind(","):
            int_part, dec_part = s.rsplit(".", 1)
            if "." in int_part:
                return None
            clean_int = int_part.replace(",", "")
            if not clean_int.isdigit() or not dec_part.isdigit():
                return None
            return sign * Decimal(f"{clean_int}.{dec_part}")
        else:
            # Vietnamese thousands + decimal: '1.285.034,50'
            int_part, dec_part = s.rsplit(",", 1)
            if "," in int_part:
                return None
            clean_int = int_part.replace(".", "")
            if not clean_int.isdigit() or not dec_part.isdigit():
                return None
            return sign * Decimal(f"{clean_int}.{dec_part}")

    if "," in s:
        if _COMMA_THOUSANDS_RE.match(s):
            return sign * Decimal(s.replace(",", ""))
        if s.count(",") == 1:
            a, b = s.split(",")
            if a.isdigit() and b.isdigit():
                return sign * Decimal(f"{a}.{b}")
        return None

    if "." in s:
        if _MULTI_DOT_THOUSANDS_RE.match(s):
            return sign * Decimal(s.replace(".", ""))
        if _SINGLE_DOT_THOUSANDS_RE.match(s) and (has_currency or prefer_vn_thousands_dot):
            return sign * Decimal(s.replace(".", ""))
        try:
            return sign * Decimal(s)
        except InvalidOperation:
            return None

    if s.isdigit():
        return sign * Decimal(s)
    return None


def parse_vn_money(val: Any) -> int | None:
    """Parse any Vietnamese currency/amount value to integer VND (half-up rounded).

    """
    d = _parse_decimal_core(val, prefer_vn_thousands_dot=True)
    if d is None:
        return None
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def parse_vn_number(val: Any, *, prefer_vn_thousands_dot: bool = False) -> float | None:
    """Parse a general numeric value to float."""
    d = _parse_decimal_core(val, prefer_vn_thousands_dot=prefer_vn_thousands_dot)
    if d is None:
        return None
    return float(d)


_LEADING_QTY_RE = re.compile(r"^([+-]?\d+(?:[.,]\d+)?)\s*(.*)$")


def parse_leading_qty(val: Any) -> tuple[float | None, str | None]:
    """Extract (numeric_quantity, trailing_unit_or_None) from cells like '3 xe 4m3', '2 thùng'.

    Critically avoids merging digits inside the unit ('4m3') into the quantity ('3').
    """
    if val is None or isinstance(val, bool) or isinstance(val, (date, datetime)):
        return None, None
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            return None, None
        return float(val), None
    if not isinstance(val, str):
        return None, None

    s = _clean_text(val)
    if not s or s.lower() in _EMPTY_TOKENS:
        return None, None

    if _SPACE_THOUSANDS_RE.match(s):
        return float(s.replace(" ", "")), None
    if _COMMA_THOUSANDS_RE.match(s):
        return float(s.replace(",", "")), None

    m = _LEADING_QTY_RE.match(s)
    if not m:
        return None, None
    num_str, rest = m.group(1), m.group(2).strip()
    num_val = float(num_str.replace(",", "."))
    return num_val, (rest if rest else None)


def parse_leading_qty_value(val: Any) -> float | None:
    q, _ = parse_leading_qty(val)
    return q


# --- Date & Datetime Parsing ---

_ISO_DT_RE = re.compile(
    r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?$"
)
_DMY_FULL_RE = re.compile(
    r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}))?)?$"
)
_VN_TEXT_DATE_RE = re.compile(
    r"^(?:ngày\s+)?(\d{1,2})\s*(?:thg|tháng|thang)\s*(\d{1,2})(?:[,\s]+(?:năm\s+|nam\s+)?)(\d{4})$",
    re.IGNORECASE,
)
_YEARLESS_DM_RE = re.compile(r"^(\d{1,2})[/\-](\d{1,2})$")
_EXCEL_SERIAL_STR_RE = re.compile(r"^\d{5}(?:\.\d+)?$")


def extract_year_from_name(name: str) -> int | None:
    """Extract 4-digit year (2020..2035) or sheet month-year ('T06-25' -> 2025) from sheet/file name."""
    s = _clean_text(name)
    m4 = re.search(r"(?<!\d)(20[2-3]\d)(?!\d)", s)
    if m4:
        return int(m4.group(1))
    m2 = re.search(r"(?:tháng|thang|t)\s*\d{1,2}[/\-_](2[0-9]|3[0-5])(?!\d)", s, re.IGNORECASE)
    if m2:
        return 2000 + int(m2.group(1))
    return None


def _safe_datetime(
    y: int, mo: int, d: int, hh: int = 0, mm: int = 0, ss: int = 0
) -> datetime | None:
    if not (1990 <= y <= 2100):
        return None
    try:
        return datetime(y, mo, d, hh, mm, ss)
    except ValueError:
        return None


def parse_vn_datetime(
    val: Any,
    *,
    default_year: int | None = None,
    allow_excel_serial: bool = True,
) -> datetime | None:
    """Parse all 5+ mixed Vietnamese/Excel date & timestamp formats to datetime."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, datetime):
        return val
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day)
    if isinstance(val, (int, float)):
        if not math.isfinite(val) or not allow_excel_serial:
            return None
        if 35000 <= val <= 60000:
            days = int(val)
            frac_seconds = int(round((float(val) - days) * 86400))
            base = datetime(1899, 12, 30) + timedelta(days=days, seconds=frac_seconds)
            return base
        return None
    if not isinstance(val, str):
        return None

    s = _clean_text(val)
    if not s or s.lower() in _EMPTY_TOKENS:
        return None

    if allow_excel_serial and _EXCEL_SERIAL_STR_RE.match(s):
        fval = float(s)
        if 35000 <= fval <= 60000:
            days = int(fval)
            frac_seconds = int(round((fval - days) * 86400))
            return datetime(1899, 12, 30) + timedelta(days=days, seconds=frac_seconds)

    # ISO YYYY-MM-DD [HH:MM[:SS]]
    m_iso = _ISO_DT_RE.match(s)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        hh = int(m_iso.group(4) or 0)
        mm = int(m_iso.group(5) or 0)
        ss = int(m_iso.group(6) or 0)
        return _safe_datetime(y, mo, d, hh, mm, ss)

    m_vn = _VN_TEXT_DATE_RE.match(s)
    if m_vn:
        return _safe_datetime(int(m_vn.group(3)), int(m_vn.group(2)), int(m_vn.group(1)))

    # DD/MM/YYYY [HH:MM[:SS]]
    m_dmy = _DMY_FULL_RE.match(s)
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if y < 100:
            y += 2000
        hh = int(m_dmy.group(4) or 0)
        mm = int(m_dmy.group(5) or 0)
        ss = int(m_dmy.group(6) or 0)
        return _safe_datetime(y, mo, d, hh, mm, ss)

    # Yearless 'D/M' using sheet year (rulebook §8)
    if default_year is not None:
        m_dm = _YEARLESS_DM_RE.match(s)
        if m_dm:
            return _safe_datetime(default_year, int(m_dm.group(2)), int(m_dm.group(1)))

    return None


def parse_vn_date(
    val: Any,
    *,
    default_year: int | None = None,
    allow_excel_serial: bool = True,
) -> date | None:
    dt = parse_vn_datetime(val, default_year=default_year, allow_excel_serial=allow_excel_serial)
    return dt.date() if dt is not None else None


# --- Canonical Status, Payment, Channel & Customer Normalizers ---

_EXACT_COMPLETED = frozenset(
    {
        "hoàn thành",
        "hoan thanh",
        "đã hoàn thành",
        "da hoan thanh",
        "thành công",
        "thanh cong",
        "đã lấy",
        "da lay",
        "đã xong",
        "da xong",
        "xong",
        "ok",
        "completed",
        "complete",
        "done",
        "đã giao",
        "da giao",
        "đã nhập hàng",
        "da nhap hang",
        "received",
        "đang hoạt động",
        "dang hoat dong",
    }
)

_EXACT_CANCELLED = frozenset(
    {
        "hủy",
        "huỷ",
        "huy",
        "đã hủy",
        "đã huỷ",
        "da huy",
        "huỷ đơn",
        "hủy đơn",
        "huy don",
        "đã hủy đơn",
        "đã huỷ đơn",
        "da huy don",
        "không giao được",
        "khong giao duoc",
        "khách hủy",
        "khách huỷ",
        "khach huy",
        "cancelled",
        "canceled",
        "cancel",
        "bị hủy",
        "bị huỷ",
    }
)

_EXACT_RETURNED = frozenset(
    {
        "trả hàng",
        "tra hang",
        "đã trả hàng",
        "da tra hang",
        "đã hoàn hàng",
        "da hoan hang",
        "hoàn hàng",
        "hoan hang",
        "hàng trả về",
        "hang tra ve",
        "trả lại",
        "tra lai",
        "trả lại hàng",
        "tra lai hang",
        "khách mang trả",
        "khach mang tra",
        "khách trả lại",
        "khach tra lai",
        "khách trả",
        "khach tra",
        "khách trả hàng",
        "đổi trả",
        "doi tra",
        "hoàn trả",
        "hoan tra",
        "returned",
        "return",
    }
)

_EXACT_DELIVERING = frozenset(
    {
        "đang giao",
        "dang giao",
        "đang giao hàng",
        "dang giao hang",
        "đang xử lý",
        "dang xu ly",
        "đang giao dịch",
        "dang giao dich",
        "đang gửi",
        "dang gui",
        "đang ship",
        "dang ship",
        "đang vận chuyển",
        "dang van chuyen",
        "chưa giao",
        "chua giao",
        "delivering",
        "shipping",
        "processing",
    }
)


def _classify_status_token(s_low: str) -> str | None:
    if not s_low:
        return None
    if s_low in _EXACT_CANCELLED:
        return "cancelled"
    if s_low in _EXACT_RETURNED:
        return "returned"
    if s_low in _EXACT_DELIVERING:
        return "delivering"
    if s_low in _EXACT_COMPLETED:
        return "completed"

    # Phrase-level fallback while carefully avoiding 'trả góp' / 'trả nợ' / 'trả trước'!
    if any(k in s_low for k in ("huỷ", "hủy", "cancel", "không giao được")):
        return "cancelled"
    if any(
        k in s_low
        for k in (
            "trả hàng",
            "hoàn hàng",
            "hàng trả về",
            "trả lại hàng",
            "khách mang trả",
            "khách trả lại",
            "đổi trả",
            "hoàn trả",
            "returned",
        )
    ):
        return "returned"
    if any(k in s_low for k in ("đang giao", "đang vận chuyển", "đang ship", "đang gửi", "chưa giao", "đang xử lý")):
        return "delivering"
    if any(k in s_low for k in ("hoàn thành", "thành công", "đã giao", "đã xong")):
        return "completed"
    return None


def normalize_order_status(status_val: Any, note_val: Any = None) -> str:
    """Normalize order status into {'completed', 'cancelled', 'returned', 'delivering', 'unknown'}.

    If status_val is missing/None and note_val is supplied, falls back to rulebook §8 note status.
    """
    if isinstance(status_val, str):
        s_low = re.sub(r"\s+", " ", _clean_text(status_val).lower())
        if s_low and s_low not in _EMPTY_TOKENS:
            mapped = _classify_status_token(s_low)
            return mapped if mapped is not None else "unknown"

    if note_val is not None:
        return normalize_note_as_status(note_val)
    return "unknown"


def normalize_note_as_status(note_val: Any) -> str:
    """Infer status from notes and default to completed."""
    if isinstance(note_val, str):
        s_low = re.sub(r"\s+", " ", _clean_text(note_val).lower())
        mapped = _classify_status_token(s_low)
        if mapped in ("cancelled", "returned", "delivering"):
            return mapped
    return "completed"


def normalize_payment_method(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = re.sub(r"\s+", " ", _clean_text(val).lower())
    if not s or s in _EMPTY_TOKENS:
        return None
    if s in ("tiền mặt", "tien mat", "cash", "tm"):
        return "cash"
    if s in ("chuyển khoản", "chuyen khoan", "transfer", "bank", "ck"):
        return "transfer"
    if s in ("ví điện tử", "vi dien tu", "ewallet", "e-wallet", "momo", "zalopay", "vnpay"):
        return "ewallet"
    if "cod" in s or "thu hộ" in s or "thu ho" in s:
        return "cod"
    if s in ("ghi nợ", "ghi no", "debt", "nợ", "mua chịu", "mua chiu", "trả góp", "tra gop"):
        return "debt"
    return None


def normalize_sales_channel(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = re.sub(r"\s+", " ", _clean_text(val).lower())
    if not s or s in _EMPTY_TOKENS:
        return None
    if s in ("store", "tại tiệm", "tai tiem", "tại quầy", "tai quay", "tại quán", "trực tiếp"):
        return "store"
    if "zalo" in s:
        return "zalo"
    if "tmđt" in s or "tmdt" in s or s in ("shopee", "lazada", "tiktok", "ecommerce"):
        return "ecommerce"
    if s in ("phone", "điện thoại", "dien thoai"):
        return "phone"
    return None


_WALKIN_TOKENS = frozenset(
    {
        "khách lẻ",
        "khach le",
        "lẻ",
        "le",
        "kl",
        "khách vãng lai",
        "khach vang lai",
        "vãng lai",
        "vang lai",
        "walk-in",
        "walkin",
    }
)


def is_walkin_customer(val: Any) -> bool:
    """Rulebook §1 & §3: True if val is None/blank or a walk-in token ('Khách lẻ', 'lẻ', 'kl')."""
    if val is None or isinstance(val, bool):
        return True
    if not isinstance(val, str):
        return False
    s = re.sub(r"\s+", " ", _clean_text(val).lower())
    return s in _EMPTY_TOKENS or s in _WALKIN_TOKENS


def normalize_customer_key(val: Any) -> str | None:
    """Canonical identity key for shops WITHOUT customer codes (rulebook §3):
    - Walk-in / blank -> None
    - Unifies case, punctuation, and spacing inside phone numbers:
    - Preserves distinct words and numbers ('Anh Minh 1' != 'Anh Minh 2').
    """
    if is_walkin_customer(val):
        return None
    s = unicodedata.normalize("NFC", str(val)).lower()
    chars = [ch if (ch.isalnum() or ch.isspace()) else " " for ch in s]
    norm = " ".join("".join(chars).split())
    if not norm:
        return None
    # Collapse spaces strictly between digits so formatted phone numbers unify
    # Only apply to digit groups where at least one group has >= 3 digits (phone numbers), preserving '1 2'
    norm = re.sub(
        r"\b0\d{1,3}(?:\s+\d{2,4}){1,3}\b",
        lambda m: m.group(0).replace(" ", ""),
        norm,
    )
    return norm


def is_pseudo_item_row(item_name: Any) -> str | None:
    """Classify pseudo-product line rows found inside order item tables (Trap 8):
    - 'voucher': order-level discount/voucher row (excluded from §1 revenue, included in payable/debt)
    - 'shipping': shipping fee row (excluded from §1 revenue, included in payable/debt)
    - 'service_fee': restaurant service fee ('Phí phục vụ' — INCLUDED in §1/§3 revenue, EXCLUDED from product ranking/counts)
    - None: normal product/item
    """
    if not isinstance(item_name, str):
        return None
    s = re.sub(r"\s+", " ", _clean_text(item_name).lower())
    if s in ("voucher", "mã giảm giá", "ma giam gia", "giảm giá đơn", "khuyến mãi đơn"):
        return "voucher"
    if s in ("phí ship", "phi ship", "phí giao hàng", "phi giao hang", "tiền ship", "tien ship"):
        return "shipping"
    if s in ("phí phục vụ", "phi phuc vu"):
        return "service_fee"
    return None


# Common uncomposed Telex tokens seen in Vietnamese questions (non-destructive annotation helper)
_COMMON_TELEX_MAP: dict[str, str] = {
    "tieenf": "tiền",
    "cuwar": "cửa",
    "ddown": "đơn",
    "dduwowcj": "được",
    "nowj": "nợ",
    "khoong": "không",
    "toongr": "tổng",
    "soos": "số",
    "laf": "là",
    "ddeens": "đến",
    "thaangs": "tháng",
    "ngayf": "ngày",
    "baans": "bán",
    "nhaapj": "nhập",
    "hangf": "hàng",
    "haangf": "hàng",
    "khachf": "khách",
    "khaachs": "khách",
    "nhieuf": "nhiều",
    "nhieeus": "nhiều",
    "baoos": "báo",
    "maays": "mấy",
    "tuwf": "từ",
    "voiwis": "với",
    "vowis": "với",
    "truwowcs": "trước",
    "nafy": "này",
    "naof": "nào",
    "nàoo": "nào",
}


def extract_telex_hints(question: str) -> dict[str, str]:
    """Return mapping {raw_token: decoded_vietnamese} for uncomposed Telex typos in a question."""
    hints: dict[str, str] = {}
    for tok in re.findall(r"\b\w+\b", unicodedata.normalize("NFC", question)):
        low = tok.lower()
        if low in _COMMON_TELEX_MAP:
            hints[tok] = _COMMON_TELEX_MAP[low]
    return hints
