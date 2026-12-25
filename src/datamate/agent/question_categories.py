"""Shared lexical categories for research reporting and example retrieval."""

import re
import unicodedata

# First match wins; order goes from specific to generic. Patterns run on accent-stripped lowercase text.
# ponytail: lexical heuristic, good enough for error bucketing; swap for a labelled classifier if buckets drift.
CATEGORIES: list[tuple[str, str]] = [
    ('tet', r'\btet\b'),
    ('cancel', r'\b(huy|hoan don|doi y)\b'),
    ('return', r'\b(tra hang|tra lai|doi tra|hoan tra)\b'),
    ('debt', r'\b(cong no|no nhieu|con no|dang no|ban chiu|ghi no|tra no|thu no|no them|tien no|so no|chua tra|thieu tien|tra gop|tien gop|ky gop|qua han|no\b)'),
    ('inventory', r'\b(ton|trong kho|con hang|het hang|het han|can date|sap het|nhap kho|xuat kho|kiem kho|chan\b.*\ble)\b'),
    ('purchase', r'\b(nhap|nha cung cap|ncc|phieu nhap|lay hang|cat hang)\b'),
    ('profit', r'\b(lai|loi nhuan|loi|gia von|bien loi)\b'),
    ('hr', r'\b(nhan vien|nv\d*|tho|ca lam|cham cong|luong|di lam|ngay cong|nghi phep|tang ca|di tre|chuyen can|cham chi)\b'),
    ('shift', r'\bca (sang|chieu|toi|dem|trua)\b'),
    ('service', r'\b(sua xe|sua chua|vo sua|xua xe|bao hanh|bao duong|thay nhot|luot xe|nuot xe)\b'),
    ('price', r'\b(gia ban|gia niem yet|tang gia|giam gia|doi gia|gia\b(?! tri))'),
    ('customer', r'\b(khach|kh|ai mua)\b'),
    ('item_stats', r'(it nhat \d+ don|\d+ don (khac nhau )?tro len|\b(mat hang|mon|sp) (bi )?e\b|\be nhat\b|ban (ko|khong) (duoc|dc))'),
    ('ranking', r'\b(ban chay|chay nhat|ban nhieu nhat|hot nhat|ban it nhat|ban cham|top|xep hang|ua chuong|ban gioi)\b'),
    ('revenue', r'\b(doanh thu|doanhthu|dthu|dt|doanh so|tien ban|bao nhieu tien|bnhiu tien|bn tien|nhieu tien|revenue)\b'),
    ('quantity', r'\b(may|bao nhieu|bn|bnhiu|tong cong)\s+(chai|ly|cai|hop|lon|goi|vi|lo|bao(?! nhieu)|kg|thung|chiec|phan|tui|bich|tuyp|cuon|vien|ong|m3|tam|suat|dia)\b'),
    ('order_count', r'\b(may don|bao nhieu don|so don|bnhiu don|bn don|bnh don|luot|dot giao|dot hang|so ly|so phan)\b'),
    ('revenue', r'\b(ban duoc|ban dc|thu duoc|thu ve|ban ra|gia tri)\b'),
    ('order_count', r'\b(don|dh|bill|o do)\b'),
]
_COMPILED = [(name, re.compile(pattern)) for name, pattern in CATEGORIES]


def normalize(text: str) -> str:
    text = unicodedata.normalize('NFD', text.lower().replace('đ', 'd'))
    return ' '.join(''.join(c for c in text if unicodedata.category(c) != 'Mn').split())


def categorize(question: str) -> str:
    text = normalize(question)
    return next((name for name, pattern in _COMPILED if pattern.search(text)), 'other')
