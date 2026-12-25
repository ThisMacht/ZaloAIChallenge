"""Unseen-Domain Dirty Tabular Business & Execution-Verified Trajectory Generator (`DataMate-Synth`).

Synthesizes businesses across 10 unseen Vietnamese industries (none in train or public_test),
injects all 12 dirty-data pathologies, pairs each business with a Counterfactual RulebookSpec,
and verifies every QA item by executing BOTH Path A (DuckDB SQL) and Path B (Procedural Pandas)
against our real Stage 0 `compile_business()` DuckDB database!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
import json
import hashlib
from pathlib import Path
import random
import sqlite3
from typing import Any

import openpyxl

from datamate.agent.executor import PersistentSandboxPool, answers_equivalent
from datamate.agent.prompts import (
    build_auditor_prompt,
    build_question_prompt,
    build_shared_prefix_content,
)
from datamate.compiler import compile_business
from datamate.rt.calendar_tool import SolarLunarCalendar
from datamate.synth.counterfactual_rules import (
    RulebookSpec,
    render_rulebook_markdown,
    sample_rulebook_spec,
)

UNSEEN_DOMAINS: dict[str, dict[str, Any]] = {
    "salon_spa": {
        "title": "Tiệm tóc & Spa làm đẹp",
        "items": [
            ("DV001", "Cắt gội tạo kiểu nam", "lượt", 120_000),
            ("DV002", "Uốn tóc phục hồi collagen", "lượt", 850_000),
            ("DV003", "Nhuộm phủ bạc thảo dược", "lượt", 650_000),
            ("DV004", "Chăm sóc da mặt chuyên sâu", "liệu trình", 490_000),
            ("DV005", "Gội đầu dưỡng sinh 60p", "lượt", 190_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": False,
    },
    "nha_nghi_homestay": {
        "title": "Homestay & Lưu trú ngắn ngày",
        "items": [
            ("PH101", "Phòng đơn tiêu chuẩn", "đêm", 380_000),
            ("PH102", "Phòng đôi ban công", "đêm", 550_000),
            ("PH201", "Phòng gia đình 4 người", "đêm", 890_000),
            ("PH202", "Căn studio view biển", "đêm", 1_250_000),
        ],
        "fee_name": "Phí phục vụ",
        "qty_is_float": False,
    },
    "trung_tam_gia_su": {
        "title": "Trung tâm ngoại ngữ & Luyện thi",
        "items": [
            ("KH01", "Giao tiếp tiếng Anh cơ bản", "khoá", 2_400_000),
            ("KH02", "Luyện thi IELTS 6.5+", "khoá", 4_800_000),
            ("KH03", "Toán tư duy tiểu học", "tháng", 1_200_000),
            ("KH04", "Tiếng Trung thương mại HSK3", "khoá", 2_900_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": False,
    },
    "phong_kham_nha_khoa": {
        "title": "Phòng khám Nha khoa",
        "items": [
            ("NK001", "Cạo vôi răng siêu âm", "lần", 250_000),
            ("NK002", "Trám răng thẩm mỹ Composite", "răng", 400_000),
            ("NK003", "Tẩy trắng răng Plasma", "liệu trình", 1_800_000),
            ("NK004", "Bọc răng sứ Zirconia", "răng", 3_500_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": False,
    },
    "cua_hang_thoi_trang": {
        "title": "Shop Thời trang & Phụ kiện",
        "items": [
            ("TT001", "Áo sơ mi linen trắng (M)", "cái", 320_000),
            ("TT002", "Quần tây ống suông đen (L)", "cái", 450_000),
            ("TT003", "Đầm hoa nhí cổ vuông (S)", "cái", 520_000),
            ("TT004", "Túi đeo chéo da mềm", "cái", 390_000),
            ("TT005", "Thắt lưng da khoá kim", "cái", 210_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": False,
    },
    "tiem_giat_ui": {
        "title": "Tiệm Giặt sấy & Giặt ủi",
        "items": [
            ("GU001", "Giặt sấy quần áo thường", "kg", 20_000),
            ("GU002", "Giặt hấp vest cao cấp", "bộ", 120_000),
            ("GU003", "Giặt chăn mền bông lớn", "kg", 35_000),
            ("GU004", "Giặt rèm cửa chống nắng", "kg", 40_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": True,  # decimal kg quantities & 2-decimal averages!
    },
    "dai_ly_nong_san": {
        "title": "Vựa Nông sản & Trái cây sạch",
        "items": [
            ("NS001", "Trái cây mẫu Alpha", "kg", 130_000),
            ("NS002", "Bơ sáp Đắk Lắk", "kg", 55_000),
            ("NS003", "Xoài cát Hoà Lộc", "kg", 75_000),
            ("NS004", "Cam sành Vĩnh Long", "kg", 28_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": True,
    },
    "xuong_in_quang_cao": {
        "title": "Xưởng In ấn & Bảng hiệu Quảng cáo",
        "items": [
            ("IN001", "In bạt Hiflex ngoài trời", "m2", 60_000),
            ("IN002", "In decal PP cán bóng", "m2", 110_000),
            ("IN003", "Danh thiếp giấy mỹ thuật", "hộp", 95_000),
            ("IN004", "Standee cuốn nhôm 80x200", "bộ", 280_000),
        ],
        "fee_name": "Phí thiết kế",
        "qty_is_float": True,
    },
    "cua_hang_thu_cung": {
        "title": "Pet Shop & Spa Thú cưng",
        "items": [
            ("TC001", "Hạt Royal Canin Indoor 2kg", "túi", 460_000),
            ("TC002", "Cát đậu nành vệ sinh mèo 6L", "túi", 135_000),
            ("TC003", "Tắm cắt tỉa lông chó nhỏ", "lượt", 280_000),
            ("TC004", "Pate cá ngừ cho mèo 85g", "lon", 24_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": False,
    },
    "bang_cham_cong_hr": {
        "title": "Xưởng Gia công May mặc & Chấm công",
        "items": [
            ("GC001", "Gia công áo thun xuất khẩu", "lô", 4_500_000),
            ("GC002", "Gia công quần kaki đồng phục", "lô", 6_200_000),
            ("GC003", "Thêu logo vi tính theo mẫu", "lô", 1_800_000),
        ],
        "fee_name": "Phí dịch vụ",
        "qty_is_float": False,
    },
}

_CUSTOMERS = [
    ("KH001", "Khách mẫu 1", "0000000001"),
    ("KH002", "Khách mẫu 2", "0000000002"),
    ("KH003", "Khách mẫu 3", "0000000003"),
    ("KH004", "Khách mẫu 4", "0000000004"),
    ("KH005", "Khách mẫu 5", "0000000005"),
    ("KH006", "Khách mẫu 6", "0000000006"),
]

_EMPLOYEES = [
    ("NV01", "Nhân viên mẫu 1", 320_000),
    ("NV02", "Nhân viên mẫu 2", 350_000),
    ("NV03", "Nhân viên mẫu 3", 300_000),
    ("NV04", "Nhân viên mẫu 4", 380_000),
]

_DIRTY_STATUS_MAP = {
    "completed": ["Đã hoàn thành", "Thành công", "xong", "đã lấy", "ok"],
    "cancelled": ["Đã hủy", "Huỷ đơn", "khách hủy", "Không giao được"],
    "returned": ["Đã trả hàng", "trả lại hàng", "Đổi trả", "hàng trả về"],
    "delivering": ["Đang giao hàng", "đang vận chuyển", "Đang xử lý", "chưa giao"],
}


def _dirty_money(val: int, rng: random.Random) -> Any:
    mode = rng.randint(0, 6)
    if mode == 0:
        return val
    if mode == 1:
        return f"{val:,}".replace(",", ".") + "đ"
    if mode == 2:
        return f"{val:,}.0000"
    if mode == 3 and val % 1000 == 0:
        return f"{val // 1000}k"
    if mode == 4 and val >= 100_000 and val % 100 == 0:  # "x,xxxxtr" is exact only to 100 VND
        tr = val / 1_000_000
        return f"{tr:.4f}".rstrip("0").rstrip(".").replace(".", ",") + "tr"
    if mode == 5 and val >= 1_000_000 and val % 1000 == 0:
        m = val // 1_000_000
        rem = (val % 1_000_000) // 1000
        if rem > 0:
            return f"{m}tr{rem:03d}"
    return f"{val:,}"


def _dirty_date(d: date, rng: random.Random, allow_yearless: bool = True) -> Any:
    mode = rng.randint(0, 4)
    if mode == 0:
        return (d - date(1899, 12, 30)).days  # Excel serial int!
    if mode == 1:
        return f"{d.day} thg {d.month} {d.year}"
    if mode == 2:
        return d.strftime("%d/%m/%Y")
    if mode == 3 and allow_yearless:
        return f"{d.day}/{d.month}"
    return d.isoformat()


@dataclass
class VerifiedSynthSample:
    sample_id: str
    business_id: str
    domain_key: str
    rulebook_variant: str
    question_obj: dict[str, Any]
    answer_obj: dict[str, Any]
    sql_system_prefix: str
    pandas_system_prefix: str
    auditor_system_prefix: str
    user_prompt: str
    gold_sql_response: str
    gold_pandas_response: str
    auditor_user_prompt: str | None = None
    gold_auditor_response: str | None = None


def generate_synthetic_business_and_qa(
    out_root: Path,
    biz_index: int,
    domain_key: str,
    seed: int,
    calendar_csv_path: Path,
    pool: PersistentSandboxPool,
) -> list[VerifiedSynthSample]:
    """Create 1 synthetic dirty business package on disk, compile it with Stage 0,
    and generate execution-verified SQL + Pandas + Auditor trajectories!
    """
    rng = random.Random(seed)
    dom = UNSEEN_DOMAINS[domain_key]
    spec: RulebookSpec = sample_rulebook_spec(rng, counterfactual_prob=0.60)

    biz_id = f"syn_{biz_index:03d}_{domain_key[:8]}"
    split_dir = out_root / biz_id
    biz_dir = split_dir / "data" / biz_id
    biz_dir.mkdir(parents=True, exist_ok=True)

    rulebook_md = render_rulebook_markdown(spec)
    (split_dir / "rulebook.md").write_text(rulebook_md, encoding="utf-8")

    # Simulate 3 consecutive months of dirty orders (e.g. 2025-04 .. 2025-06)
    months = [(2025, 4), (2025, 5), (2025, 6)]
    storage_kind = rng.choice(["xlsx_multisheet", "csv", "sqlite"])

    orders_rows_by_month: dict[tuple[int, int], list[list[Any]]] = {m: [] for m in months}
    debt_payments: list[list[Any]] = []
    ord_seq = 1
    # Canonical world facts recorded before dirty export; consumed only by the independent oracle.
    world_orders: list[dict[str, Any]] = []
    world_payments: list[dict[str, Any]] = []

    for yr, mo in months:
        n_orders = rng.randint(28, 42)
        for _ in range(n_orders):
            day = rng.randint(1, 28)
            hr = rng.randint(6, 21)
            mn = rng.randint(0, 59)
            dt = datetime(yr, mo, day, hr, mn, 10)
            d_obj = dt.date()
            oid = f"ORD{ord_seq:05d}"
            ord_seq += 1

            is_first_seed_debt = ord_seq == 2  # first generated order (ord_seq was incremented from 1 -> 2)
            is_walkin = False if is_first_seed_debt else (rng.random() < 0.22)
            if is_walkin:
                cust_code, cust_name = "", rng.choice(["Khách lẻ", "lẻ", "kl"])
            else:
                cust_code, cname, cphone = _CUSTOMERS[0] if is_first_seed_debt else rng.choice(_CUSTOMERS)
                cust_name = cname if (is_first_seed_debt or rng.random() < 0.6) else f"{cname} ({cphone})"

            st_canon = (
                "completed"
                if is_first_seed_debt
                else rng.choices(
                    ["completed", "delivering", "cancelled", "returned"],
                    weights=[0.72, 0.10, 0.10, 0.08],
                    k=1,
                )[0]
            )
            st_raw = rng.choice(_DIRTY_STATUS_MAP[st_canon])
            pay_method = (
                "Ghi nợ"
                if is_first_seed_debt
                else rng.choices(["Tiền mặt", "Chuyển khoản", "Ghi nợ", "Thu hộ (COD)"], weights=[0.4, 0.35, 0.15, 0.10])[0]
            )

            n_lines = rng.randint(1, 2)
            picked_items = rng.sample(dom["items"], k=n_lines)
            order_line_sum = 0
            world_lines: list[dict[str, Any]] = []
            world_orders.append(dict(oid=oid, date=d_obj.isoformat(), hour=hr, status=st_canon, pay=pay_method,
                                     customer_code=cust_code, walkin=is_walkin, lines=world_lines))
            for item_code, item_name, unit_name, unit_price in picked_items:
                if dom["qty_is_float"]:
                    qty = round(rng.choice([1.5, 2.0, 2.25, 3.5, 4.0, 5.75]), 2)
                    line_amt = round(qty * unit_price)
                    qty_raw: Any = f"{qty} {unit_name}" if rng.random() < 0.4 else qty
                else:
                    qty = float(rng.randint(1, 4))
                    line_amt = int(qty) * unit_price
                    qty_raw = f"{int(qty)} {unit_name}" if rng.random() < 0.4 else int(qty)

                order_line_sum += line_amt
                world_lines.append(dict(code=item_code, name=item_name, qty=qty, amount=line_amt, kind="item"))
                row = [
                    oid,
                    _dirty_date(d_obj, rng, allow_yearless=(storage_kind == "xlsx_multisheet")),
                    dt.strftime("%Y-%m-%d %H:%M:%S"),
                    cust_code,
                    cust_name,
                    item_code,
                    item_name,
                    unit_name,
                    qty_raw,
                    _dirty_money(unit_price, rng),
                    _dirty_money(line_amt, rng),
                    pay_method,
                    st_raw,
                ]
                orders_rows_by_month[(yr, mo)].append(row)
                # Occasional exact within-order export duplicate bug (rulebook §8)!
                if rng.random() < 0.03:
                    orders_rows_by_month[(yr, mo)].append(list(row))

            # Optional service/design fee pseudo-row
            if rng.random() < 0.18:
                fee_amt = 30_000
                order_line_sum += fee_amt
                world_lines.append(dict(code="FEE", name=dom["fee_name"], qty=1, amount=fee_amt, kind="fee"))
                orders_rows_by_month[(yr, mo)].append(
                    [
                        oid,
                        _dirty_date(d_obj, rng, allow_yearless=(storage_kind == "xlsx_multisheet")),
                        dt.strftime("%Y-%m-%d %H:%M:%S"),
                        cust_code,
                        cust_name,
                        "FEE",
                        dom["fee_name"],
                        "lần",
                        1,
                        _dirty_money(fee_amt, rng),
                        _dirty_money(fee_amt, rng),
                        pay_method,
                        st_raw,
                    ]
                )

            # Optional shipping fee row (excluded from §1 revenue, included in debt!)
            ship_amt = 25_000 if rng.random() < 0.15 else 0
            if ship_amt > 0:
                world_lines.append(dict(code="SHIP", name="Phí ship", qty=1, amount=ship_amt, kind="ship"))
                orders_rows_by_month[(yr, mo)].append(
                    [
                        oid,
                        _dirty_date(d_obj, rng, allow_yearless=(storage_kind == "xlsx_multisheet")),
                        dt.strftime("%Y-%m-%d %H:%M:%S"),
                        cust_code,
                        cust_name,
                        "SHIP",
                        "Phí ship",
                        "chuyến",
                        1,
                        _dirty_money(ship_amt, rng),
                        _dirty_money(ship_amt, rng),
                        pay_method,
                        st_raw,
                    ]
                )

            if pay_method == "Ghi nợ" and st_canon != "cancelled" and not is_walkin:
                total_payable = order_line_sum + ship_amt
                frac = 0.4 if is_first_seed_debt else rng.choice([0.0, 0.4, 1.0])
                paid_part = round(total_payable * frac)
                if paid_part > 0:
                    pay_date = d_obj + timedelta(days=5 if is_first_seed_debt else rng.randint(2, 25))
                    world_payments.append(dict(oid=oid, date=pay_date.isoformat(), amount=paid_part))
                    debt_payments.append(
                        [oid, cust_code, cust_name, _dirty_date(pay_date, rng, allow_yearless=False), _dirty_money(paid_part, rng)]
                    )

    headers = [
        "Mã đơn",
        "Ngày đặt",
        "Giờ tạo",
        "Mã KH",
        "Khách hàng",
        "Mã hàng",
        "Tên hàng",
        "ĐVT",
        "Số lượng",
        "Đơn giá",
        "Thành tiền",
        "Thanh toán",
        "Trạng thái",
    ]

    # Write business files using dirty Excel / CSV / SQLite
    if storage_kind == "xlsx_multisheet":
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        for yr, mo in months:
            ws = wb.create_sheet(title=f"Tháng {mo:02d}-{yr}")
            ws.append(["SỔ CHI TIẾT GIAO DỊCH"] + [""] * (len(headers) - 1))
            ws.append(headers)
            for r in orders_rows_by_month[(yr, mo)]:
                ws.append(r)
            ws.append(["Tổng tháng", "", "", "", "", "", "", "", "", "", "999.999.000đ", "", ""])
            ws.append(["Tiền tệ của cửa hàng mẫu: VND"] + [""] * (len(headers) - 1))
        wb.save(biz_dir / "SoBanHang.xlsx")

        wb_pay = openpyxl.Workbook()
        ws_p = wb_pay.active
        ws_p.title = "ThuNo"
        ws_p.append(["Mã đơn", "Mã KH", "Khách hàng", "Ngày trả", "Số tiền thu"])
        for pr in debt_payments:
            ws_p.append(pr)
        wb_pay.save(biz_dir / "SoThuNo.xlsx")

    elif storage_kind == "csv":
        import csv

        with (biz_dir / "so_ban_hang.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(headers)
            for m in months:
                w.writerows(orders_rows_by_month[m])
        with (biz_dir / "so_thu_no.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Mã đơn", "Mã KH", "Khách hàng", "Ngày trả", "Số tiền thu"])
            w.writerows(debt_payments)

    else:
        (biz_dir / "pos.sqlite").unlink(missing_ok=True)
        s_con = sqlite3.connect(biz_dir / "pos.sqlite")
        cols_sql = ", ".join(f'"{h}" TEXT' for h in headers)
        s_con.execute(f"CREATE TABLE so_ban_hang ({cols_sql})")
        placeholders = ", ".join("?" for _ in headers)
        for m in months:
            s_con.executemany(
                f"INSERT INTO so_ban_hang VALUES ({placeholders})",
                [[str(x) for x in r] for r in orders_rows_by_month[m]],
            )
        s_con.execute(
            'CREATE TABLE so_thu_no ("Mã đơn" TEXT, "Mã KH" TEXT, "Khách hàng" TEXT, "Ngày trả" TEXT, "Số tiền thu" TEXT)'
        )
        s_con.executemany(
            "INSERT INTO so_thu_no VALUES (?, ?, ?, ?, ?)",
            [[str(x) for x in r] for r in debt_payments],
        )
        s_con.commit()
        s_con.close()

    # Add wide 15-day HR timesheet workbook on HR/tutoring/salon businesses to train wide-matrix melting!
    has_hr_sheet = domain_key in ("bang_cham_cong_hr", "trung_tam_gia_su", "salon_spa")
    if has_hr_sheet:
        wb_hr = openpyxl.Workbook()
        ws_hr = wb_hr.active
        ws_hr.title = "ChamCong_T05_2025"
        day_cols = [str(d) for d in range(1, 16)]
        ws_hr.append(["Mã NV", "Họ tên", "Lương ngày", *day_cols])
        marks = ["X", "X", "X", "P", spec.half_day_code, "KP", "TC2"]
        for emp_code, emp_name, daily_wage in _EMPLOYEES:
            row_marks = [rng.choice(marks) for _ in day_cols]
            ws_hr.append([emp_code, emp_name, _dirty_money(daily_wage, rng), *row_marks])
        wb_hr.save(biz_dir / "BangChamCong.xlsx")

    readme_md = (
        f"# {dom['title']} (`{biz_id}`)\n\n"
        f"- Dữ liệu ghi nhận các giao dịch từ tháng 04/2025 đến tháng 06/2025.\n"
        f"- Bảng `so_ban_hang` lưu chi tiết từng dòng hàng/dịch vụ kèm trạng thái và hình thức thanh toán.\n"
        f"- Bảng `so_thu_no` lưu các lần khách trả tiền cho các đơn `Ghi nợ`.\n"
        + ("- File `BangChamCong.xlsx` ghi chấm công ngày 1..15 của tháng 05/2025 theo ký hiệu trong rulebook.\n" if has_hr_sheet else "")
    )
    (biz_dir / "README.md").write_text(readme_md, encoding="utf-8")

    # Compile via our real Stage 0 compiler!
    db_file = split_dir / f"{biz_id}.duckdb"
    cb, _ = compile_business(biz_dir, db_path=db_file, calendar_csv_path=calendar_csv_path)
    cal = SolarLunarCalendar.from_csv(calendar_csv_path)

    sys_sql = build_shared_prefix_content(rulebook_md, cb.dossier_markdown, mode="sql")
    sys_pd = build_shared_prefix_content(rulebook_md, cb.dossier_markdown, mode="pandas")
    sys_aud = build_shared_prefix_content(rulebook_md, cb.dossier_markdown, mode="auditor")

    valid_statuses_lit = (
        "('completed', 'delivering')" if spec.include_delivering_in_revenue else "('completed')"
    )
    valid_statuses_py = (
        "['completed', 'delivering']" if spec.include_delivering_in_revenue else "['completed']"
    )
    fee_excl_list = (
        "('Voucher', 'Phí ship')"
        if spec.include_service_fee_in_revenue
        else f"('Voucher', 'Phí ship', '{dom['fee_name']}')"
    )
    fee_excl_py = (
        "['Voucher', 'Phí ship']"
        if spec.include_service_fee_in_revenue
        else f"['Voucher', 'Phí ship', '{dom['fee_name']}']"
    )

    # Candidate QA templates spanning counterfactual rules, 2-dec numbers, pct change, VIP ranking,
    # 3-column tables, wide timesheets, and unanswerable out-of-coverage / untracked channel!
    qa_templates: list[dict[str, str]] = [
        # Q1: Counterfactual Revenue in May 2025 (as_of_date = 2025-05-25 -> partial month up to as_of_date!)
        {
            "qid": f"q_{biz_id}_rev_may",
            "as_of_date": "2025-05-25",
            "question": "Tháng này cửa hàng thu về bao nhiêu tieenf doanh thu?",
            "think_sql": (
                f"Theo rulebook ({spec.variant_id}): 'tháng này' tính từ 2025-05-01 đến hết hôm nay (2025-05-25). "
                f"Đơn tính vào doanh thu có `__order_status IN {valid_statuses_lit}`, bỏ dòng {fee_excl_list}."
            ),
            "sql_code": f"""
val = con.execute('''
    SELECT COALESCE(SUM("Thành tiền__vnd"), 0)
    FROM so_ban_hang
    WHERE "Ngày đặt__date" BETWEEN DATE '2025-05-01' AND DATE '2025-05-25'
      AND "__order_status" IN {valid_statuses_lit}
      AND "Tên hàng" NOT IN {fee_excl_list}
''').fetchone()[0]
RESULT = {{"type": "number", "answer": rt.round_vnd(val)}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "__order_status" AS st, "Tên hàng" AS item FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
mask = (
    (d_col >= date(2025, 5, 1))
    & (d_col <= AS_OF_DATE)
    & (df["st"].isin({valid_statuses_py}))
    & (~df["item"].isin({fee_excl_py}))
)
RESULT = {{"type": "number", "answer": rt.round_vnd(int(df.loc[mask, "amt"].sum()))}}
""",
            "wrong_code_for_audit": """
val = con.execute('SELECT COALESCE(SUM("Thành tiền__vnd"), 0) FROM so_ban_hang WHERE "Ngày đặt__date" BETWEEN DATE \\'2025-05-01\\' AND DATE \\'2025-05-31\\'').fetchone()[0]
RESULT = {"type": "number", "answer": rt.round_vnd(val)}
""",
        },
        # Q2: MTD % change May 1..20 vs April 1..20 (percent)
        {
            "qid": f"q_{biz_id}_mtd_pct",
            "as_of_date": "2025-05-20",
            "question": "bien dong doanh thu thang nay theo % neu doi chieu thang truoc?",
            "think_sql": (
                f"Hôm nay là 2025-05-20 -> tháng này (01/05..20/05) so với cùng kỳ tháng trước (01/04..20/04). "
                f"Áp luật doanh thu `{valid_statuses_lit}` và loại {fee_excl_list}."
            ),
            "sql_code": f"""
curr_v, prev_v = con.execute('''
    SELECT
        COALESCE(SUM(CASE WHEN "Ngày đặt__date" BETWEEN DATE '2025-05-01' AND DATE '2025-05-20' THEN "Thành tiền__vnd" ELSE 0 END), 0),
        COALESCE(SUM(CASE WHEN "Ngày đặt__date" BETWEEN DATE '2025-04-01' AND DATE '2025-04-20' THEN "Thành tiền__vnd" ELSE 0 END), 0)
    FROM so_ban_hang
    WHERE "__order_status" IN {valid_statuses_lit}
      AND "Tên hàng" NOT IN {fee_excl_list}
''').fetchone()
pct = rt.pct_change(curr_v, prev_v)
RESULT = {{"type": "unanswerable", "reason": "Kỳ trước bằng 0"}} if pct is None else {{"type": "percent", "answer": pct}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "__order_status" AS st, "Tên hàng" AS item FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
valid = df[df["st"].isin({valid_statuses_py}) & (~df["item"].isin({fee_excl_py}))].copy()
valid["d_only"] = pd.to_datetime(valid["d"]).dt.date
curr_v = int(valid.loc[(valid["d_only"] >= date(2025, 5, 1)) & (valid["d_only"] <= date(2025, 5, 20)), "amt"].sum())
prev_v = int(valid.loc[(valid["d_only"] >= date(2025, 4, 1)) & (valid["d_only"] <= date(2025, 4, 20)), "amt"].sum())
pct = rt.pct_change(curr_v, prev_v)
RESULT = {{"type": "unanswerable", "reason": "Kỳ trước bằng 0"}} if pct is None else {{"type": "percent", "answer": pct}}
""",
        },
        # Q3: Counterfactual Shift Comparison (morning vs afternoon shift hours from RulebookSpec!)
        {
            "qid": f"q_{biz_id}_shift_diff",
            "as_of_date": "2025-06-15",
            "question": "Tính doanh thu buổi chiều trừ buổi sáng cho tháng 5 năm 2025.",
            "think_sql": (
                f"Theo rulebook ({spec.variant_id}): ca sáng `{spec.morning_shift_start_hour:02d}:00–{spec.morning_shift_end_hour:02d}:59`, "
                f"ca chiều `{spec.morning_shift_end_hour + 1:02d}:00–{spec.morning_shift_end_hour + 8:02d}:59`. Chênh lệch = ca chiều - ca sáng."
            ),
            "sql_code": f"""
s_sang, s_chieu = con.execute('''
    SELECT
        COALESCE(SUM(CASE WHEN EXTRACT(HOUR FROM "Giờ tạo__ts") BETWEEN {spec.morning_shift_start_hour} AND {spec.morning_shift_end_hour} THEN "Thành tiền__vnd" ELSE 0 END), 0),
        COALESCE(SUM(CASE WHEN EXTRACT(HOUR FROM "Giờ tạo__ts") BETWEEN {spec.morning_shift_end_hour + 1} AND {spec.morning_shift_end_hour + 8} THEN "Thành tiền__vnd" ELSE 0 END), 0)
    FROM so_ban_hang
    WHERE "Ngày đặt__date" BETWEEN DATE '2025-05-01' AND DATE '2025-05-31'
      AND "__order_status" IN {valid_statuses_lit}
      AND "Tên hàng" NOT IN {fee_excl_list}
''').fetchone()
RESULT = {{"type": "number", "answer": rt.round_vnd(s_chieu - s_sang)}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Ngày đặt__date" AS d, "Giờ tạo__ts" AS ts, "Thành tiền__vnd" AS amt, "__order_status" AS st, "Tên hàng" AS item FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
hrs = pd.to_datetime(df["ts"]).dt.hour
base = (d_col >= date(2025, 5, 1)) & (d_col <= date(2025, 5, 31)) & df["st"].isin({valid_statuses_py}) & (~df["item"].isin({fee_excl_py}))
s_sang = int(df.loc[base & hrs.between({spec.morning_shift_start_hour}, {spec.morning_shift_end_hour}), "amt"].sum())
s_chieu = int(df.loc[base & hrs.between({spec.morning_shift_end_hour + 1}, {spec.morning_shift_end_hour + 8}), "amt"].sum())
RESULT = {{"type": "number", "answer": rt.round_vnd(s_chieu - s_sang)}}
""",
        },
        # Q4: Non-money 2-decimal average quantity per valid order in April 2025 (fixes train's integer-only bias!)
        {
            "qid": f"q_{biz_id}_avg_qty_2dec",
            "as_of_date": "2025-06-10",
            "question": "Trung bình mỗi đơn hợp lệ trong tháng 4/2025 có tổng số lượng mặt hàng chính (không tính phí ship, voucher, phụ phí dịch vụ) là bao nhiêu?",
            "think_sql": (
                f"Số trung bình không phải tiền -> làm tròn 2 chữ số thập phân (`rt.round_2dec`). "
                f"Đơn hợp lệ có `__order_status IN {valid_statuses_lit}`; bỏ dòng mã FEE, SHIP, Voucher."
            ),
            "sql_code": f"""
row = con.execute('''
    WITH per_order AS (
        SELECT "Mã đơn", SUM("Số lượng__qty") AS q
        FROM so_ban_hang
        WHERE "Ngày đặt__date" BETWEEN DATE '2025-04-01' AND DATE '2025-04-30'
          AND "__order_status" IN {valid_statuses_lit}
          AND "Mã hàng" NOT IN ('FEE', 'SHIP')
          AND "Tên hàng" NOT IN ('Voucher', 'Phí ship', '{dom['fee_name']}')
        GROUP BY "Mã đơn"
    )
    SELECT AVG(q) FROM per_order
''').fetchone()
RESULT = {{"type": "number", "answer": rt.round_2dec(row[0])}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Mã đơn" AS oid, "Ngày đặt__date" AS d, "Số lượng__qty" AS q, "__order_status" AS st, "Mã hàng" AS code, "Tên hàng" AS item FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
m = (
    (d_col >= date(2025, 4, 1))
    & (d_col <= date(2025, 4, 30))
    & df["st"].isin({valid_statuses_py})
    & (~df["code"].isin(["FEE", "SHIP"]))
    & (~df["item"].isin(["Voucher", "Phí ship", "{dom['fee_name']}"]))
)
per_ord = df.loc[m].groupby("oid")["q"].sum()
RESULT = {{"type": "number", "answer": rt.round_2dec(float(per_ord.mean()))}}
""",
        },
        # Q5: Diverse 3-column Table (Top 3 items by valid quantity & revenue in Q2 2025 up to as_of_date)
        {
            "qid": f"q_{biz_id}_top3_table",
            "as_of_date": "2025-06-20",
            "question": "Lập bảng top 3 mặt hàng/dịch vụ chính có doanh thu cao nhất từ đầu quý 2/2025 đến hôm nay, gồm các cột: ten_hang, tong_so_luong, doanh_thu.",
            "think_sql": (
                f"Bảng 3 cột `['ten_hang', 'tong_so_luong', 'doanh_thu']`, tính từ 2025-04-01 đến 2025-06-20, "
                f"bỏ đơn ngoài {valid_statuses_lit} và bỏ phụ phí/ship (`Mã hàng NOT IN ('FEE', 'SHIP')`). Tie-break theo `Mã hàng` tăng dần."
            ),
            "sql_code": f"""
rows = con.execute('''
    SELECT MIN("Tên hàng") AS ten_hang, SUM("Số lượng__qty") AS sl, SUM("Thành tiền__vnd") AS dt, "Mã hàng"
    FROM so_ban_hang
    WHERE "Ngày đặt__date" BETWEEN DATE '2025-04-01' AND DATE '2025-06-20'
      AND "__order_status" IN {valid_statuses_lit}
      AND "Mã hàng" NOT IN ('FEE', 'SHIP')
    GROUP BY "Mã hàng"
    ORDER BY dt DESC, "Mã hàng" ASC
    LIMIT 3
''').fetchall()
fmt_rows = [
    [r[0], int(r[1]) if float(r[1]).is_integer() else rt.round_2dec(r[1]), rt.round_vnd(r[2])]
    for r in rows
]
RESULT = {{"type": "table", "answer": {{"columns": ["ten_hang", "tong_so_luong", "doanh_thu"], "rows": fmt_rows}}}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Mã hàng" AS code, "Tên hàng" AS name, "Ngày đặt__date" AS d, "Số lượng__qty" AS q, "Thành tiền__vnd" AS amt, "__order_status" AS st FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
m = (d_col >= date(2025, 4, 1)) & (d_col <= AS_OF_DATE) & df["st"].isin({valid_statuses_py}) & (~df["code"].isin(["FEE", "SHIP"]))
g = df.loc[m].groupby("code", as_index=False).agg(name=("name", "min"), sl=("q", "sum"), dt=("amt", "sum"))
g = g.sort_values(by=["dt", "code"], ascending=[False, True]).head(3)
fmt_rows = [
    [row["name"], int(row["sl"]) if float(row["sl"]).is_integer() else rt.round_2dec(float(row["sl"])), rt.round_vnd(int(row["dt"]))]
    for _, row in g.iterrows()
]
RESULT = {{"type": "table", "answer": {{"columns": ["ten_hang", "tong_so_luong", "doanh_thu"], "rows": fmt_rows}}}}
""",
        },
        # Q6: Unanswerable — Out-of-coverage period (January 2025 when shop starts April 2025!)
        {
            "qid": f"q_{biz_id}_unans_date",
            "as_of_date": "2025-06-15",
            "question": "Tổng doanh thu tháng 01/2025 của tiệm là bao nhiêu?",
            "think_sql": (
                "Kiểm tra khoảng ngày có dữ liệu của shop (`2025-04-01`..`2025-06-28`): kỳ hỏi `2025-01-01`..`2025-01-31` "
                "nằm hoàn toàn ngoài khoảng dữ liệu -> theo mục 7 trả `unanswerable`, không trả 0."
            ),
            "sql_code": """
dmin, dmax = con.execute('SELECT MIN("Ngày đặt__date"), MAX("Ngày đặt__date") FROM so_ban_hang').fetchone()
ok, reason = rt.check_date_coverage("2025-01-01", "2025-01-31", dmin, dmax, AS_OF_DATE)
if not ok:
    RESULT = {"type": "unanswerable", "reason": "Tháng 01/2025 nằm hoàn toàn ngoài khoảng dữ liệu của cửa hàng"}
else:
    RESULT = {"type": "number", "answer": 0}
""",
            "pd_code": """
df_d = con.execute('SELECT "Ngày đặt__date" AS d FROM so_ban_hang').df()
d_ser = pd.to_datetime(df_d["d"]).dt.date.dropna()
ok, _ = rt.check_date_coverage("2025-01-01", "2025-01-31", d_ser.min(), d_ser.max(), AS_OF_DATE)
RESULT = {"type": "unanswerable", "reason": "Kỳ hỏi nằm ngoài khoảng ngày có dữ liệu"} if not ok else {"type": "number", "answer": 0}
""",
            "wrong_code_for_audit": """
RESULT = {"type": "number", "answer": 0}
""",
        },
        # Q7: Partial-coverage CONTRAST pair (Q1+Q2 first half of 2025 overlaps Apr..Jun -> ANSWERABLE per §7!)
        {
            "qid": f"q_{biz_id}_partial_cov_ans",
            "as_of_date": "2025-06-20",
            "question": "Tổng doanh thu nửa đầu năm 2025 (từ 01/01/2025 đến hôm nay) của cửa hàng là bao nhiêu?",
            "think_sql": (
                f"Theo mục 7: kỳ `2025-01-01`..`2025-06-20` có một phần nằm trong khoảng dữ liệu của shop (`04/2025..06/2025`) "
                f"nên KHÔNG trả `unanswerable`, mà tính trên phần dữ liệu hiện có theo luật doanh thu `{valid_statuses_lit}`."
            ),
            "sql_code": f"""
val = con.execute('''
    SELECT COALESCE(SUM("Thành tiền__vnd"), 0)
    FROM so_ban_hang
    WHERE "Ngày đặt__date" BETWEEN DATE '2025-01-01' AND DATE '2025-06-20'
      AND "__order_status" IN {valid_statuses_lit}
      AND "Tên hàng" NOT IN {fee_excl_list}
''').fetchone()[0]
RESULT = {{"type": "number", "answer": rt.round_vnd(val)}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "__order_status" AS st, "Tên hàng" AS item FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
m = (d_col >= date(2025, 1, 1)) & (d_col <= AS_OF_DATE) & df["st"].isin({valid_statuses_py}) & (~df["item"].isin({fee_excl_py}))
RESULT = {{"type": "number", "answer": rt.round_vnd(int(df.loc[m, "amt"].sum()))}}
""",
            "wrong_code_for_audit": """
RESULT = {"type": "unanswerable", "reason": "Không có dữ liệu quý 1 năm 2025"}
""",
        },
        # Q8: Customer Remaining Debt Table as of `as_of_date` (Rulebook §4: Ghi nợ, non-cancelled, incl. ship, COD excluded!)
        {
            "qid": f"q_{biz_id}_debt_table",
            "as_of_date": "2025-06-15",
            "question": "Tính đến hết hôm nay, lập bảng các khách hàng có mã khách còn nợ tiền cửa hàng (xếp theo số tiền còn nợ giảm dần, cùng mức nợ xếp theo mã khách tăng dần), gồm 2 cột: ma_kh, con_no.",
            "think_sql": (
                "Theo mục 4 Công nợ: chỉ tính đơn `Thanh toán = 'Ghi nợ'` (bỏ COD), không huỷ (`__order_status != 'cancelled'`), "
                "ngày đặt `<= 2025-06-15`, tổng đơn gồm cả `Phí ship` và phụ phí; trừ các khoản thu trong `so_thu_no` có `Ngày trả <= 2025-06-15`."
            ),
            "sql_code": """
rows = con.execute('''
    WITH debt_orders AS (
        SELECT "Mã đơn" AS oid, MAX("Mã KH") AS mkh, SUM("Thành tiền__vnd") AS order_total
        FROM so_ban_hang
        WHERE "Thanh toán" = 'Ghi nợ'
          AND "__order_status" != 'cancelled'
          AND "Ngày đặt__date" <= DATE '2025-06-15'
          AND TRIM(COALESCE("Mã KH", '')) != ''
        GROUP BY "Mã đơn"
    ),
    paid AS (
        SELECT "Mã đơn" AS oid, SUM("Số tiền thu__vnd") AS paid_amt
        FROM so_thu_no
        WHERE "Ngày trả__date" <= DATE '2025-06-15'
        GROUP BY "Mã đơn"
    ),
    rem_orders AS (
        SELECT d.mkh, GREATEST(d.order_total - COALESCE(p.paid_amt, 0), 0) AS rem
        FROM debt_orders d
        LEFT JOIN paid p ON d.oid = p.oid
    )
    SELECT mkh, SUM(rem) AS con_no
    FROM rem_orders
    WHERE rem > 0
    GROUP BY mkh
    ORDER BY con_no DESC, mkh ASC
''').fetchall()
RESULT = {"type": "table", "answer": {"columns": ["ma_kh", "con_no"], "rows": [[r[0], rt.round_vnd(r[1])] for r in rows]}}
""",
            "pd_code": """
df_o = con.execute('SELECT "Mã đơn" AS oid, "Mã KH" AS mkh, "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "Thanh toán" AS pay, "__order_status" AS st FROM so_ban_hang').df()
df_p = con.execute('SELECT "Mã đơn" AS oid, "Ngày trả__date" AS pd_d, "Số tiền thu__vnd" AS pamt FROM so_thu_no').df()
d_o = pd.to_datetime(df_o["d"]).dt.date
m_o = (df_o["pay"] == "Ghi nợ") & (df_o["st"] != "cancelled") & (d_o <= AS_OF_DATE) & (df_o["mkh"].fillna("").str.strip() != "")
ord_tot = df_o.loc[m_o].groupby("oid", as_index=False).agg(mkh=("mkh", "max"), order_total=("amt", "sum"))
d_p = pd.to_datetime(df_p["pd_d"]).dt.date
paid_tot = df_p.loc[d_p <= AS_OF_DATE].groupby("oid", as_index=False)["pamt"].sum()
merged = ord_tot.merge(paid_tot, on="oid", how="left")
merged["pamt"] = merged["pamt"].fillna(0)
merged["rem"] = (merged["order_total"] - merged["pamt"]).clip(lower=0)
pos = merged[merged["rem"] > 0].groupby("mkh", as_index=False)["rem"].sum()
pos = pos.sort_values(by=["rem", "mkh"], ascending=[False, True])
RESULT = {"type": "table", "answer": {"columns": ["ma_kh", "con_no"], "rows": [[r["mkh"], rt.round_vnd(int(r["rem"]))] for _, r in pos.iterrows()]}}
""",
        },
        # Q9: Counterfactual VIP Customer (`string` — uses `spec.vip_min_orders` threshold!)
        {
            "qid": f"q_{biz_id}_vip_cust",
            "as_of_date": "2025-06-25",
            "question": "Tính đến hết hôm nay, mã khách hàng nào là 'khách sộp nhất' theo quy định trong rulebook?",
            "think_sql": (
                f"Theo rulebook ({spec.variant_id}): khách sộp có giá trị trung bình mỗi đơn cao nhất trong số các khách "
                f"(bỏ khách lẻ) có từ `{spec.vip_min_orders}` đơn hợp lệ `{valid_statuses_lit}` trở lên; cùng mức thì xếp theo `Mã KH` tăng dần."
            ),
            "sql_code": f"""
row = con.execute('''
    WITH ord_rev AS (
        SELECT "Mã đơn" AS oid, MAX("Mã KH") AS mkh, SUM("Thành tiền__vnd") AS rev
        FROM so_ban_hang
        WHERE "Ngày đặt__date" <= DATE '2025-06-25'
          AND "__order_status" IN {valid_statuses_lit}
          AND "Tên hàng" NOT IN {fee_excl_list}
          AND TRIM(COALESCE("Mã KH", '')) != ''
        GROUP BY "Mã đơn"
    ),
    per_cust AS (
        SELECT mkh, COUNT(*) AS n_ord, SUM(rev) AS tot_rev
        FROM ord_rev
        GROUP BY mkh
        HAVING COUNT(*) >= {spec.vip_min_orders}
    )
    SELECT mkh, tot_rev, n_ord FROM per_cust
''').fetchall()
if not row:
    RESULT = {{"type": "unanswerable", "reason": "Không có khách nào đủ số đơn tối thiểu"}}
else:
    ranked = sorted(row, key=lambda r: (-rt.round_vnd(r[1] / r[2]), r[0]))
    RESULT = {{"type": "string", "answer": ranked[0][0]}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Mã đơn" AS oid, "Mã KH" AS mkh, "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "__order_status" AS st, "Tên hàng" AS item FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
m = (
    (d_col <= AS_OF_DATE)
    & df["st"].isin({valid_statuses_py})
    & (~df["item"].isin({fee_excl_py}))
    & (df["mkh"].fillna("").str.strip() != "")
)
ord_df = df.loc[m].groupby("oid", as_index=False).agg(mkh=("mkh", "max"), rev=("amt", "sum"))
cust_df = ord_df.groupby("mkh", as_index=False).agg(n_ord=("oid", "count"), tot_rev=("rev", "sum"))
elig = cust_df[cust_df["n_ord"] >= {spec.vip_min_orders}].copy()
if elig.empty:
    RESULT = {{"type": "unanswerable", "reason": "Không có khách đủ điều kiện"}}
else:
    elig["aov"] = elig.apply(lambda r: rt.round_vnd(float(r["tot_rev"]) / int(r["n_ord"])), axis=1)
    elig = elig.sort_values(by=["aov", "mkh"], ascending=[False, True])
    RESULT = {{"type": "string", "answer": str(elig.iloc[0]["mkh"])}}
""",
        },
        # Q10: Boolean — Strictly increasing monthly revenue across April, May, June 2025
        {
            "qid": f"q_{biz_id}_trend_bool",
            "as_of_date": "2025-06-30",
            "question": "Doanh thu mỗi tháng trong quý 2/2025 có tăng liên tiếp qua cả 3 tháng (tháng 4 < tháng 5 < tháng 6) hay không?",
            "think_sql": f"Tính doanh thu hợp lệ `{valid_statuses_lit}` (loại {fee_excl_list}) của tháng 4, 5, 6/2025 và kiểm tra `r4 < r5 < r6`.",
            "sql_code": f"""
r4, r5, r6 = con.execute('''
    SELECT
        COALESCE(SUM(CASE WHEN EXTRACT(MONTH FROM "Ngày đặt__date") = 4 THEN "Thành tiền__vnd" ELSE 0 END), 0),
        COALESCE(SUM(CASE WHEN EXTRACT(MONTH FROM "Ngày đặt__date") = 5 THEN "Thành tiền__vnd" ELSE 0 END), 0),
        COALESCE(SUM(CASE WHEN EXTRACT(MONTH FROM "Ngày đặt__date") = 6 THEN "Thành tiền__vnd" ELSE 0 END), 0)
    FROM so_ban_hang
    WHERE "Ngày đặt__date" BETWEEN DATE '2025-04-01' AND DATE '2025-06-30'
      AND "__order_status" IN {valid_statuses_lit}
      AND "Tên hàng" NOT IN {fee_excl_list}
''').fetchone()
RESULT = {{"type": "boolean", "answer": bool(r4 < r5 and r5 < r6)}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "__order_status" AS st, "Tên hàng" AS item FROM so_ban_hang').df()
dt_s = pd.to_datetime(df["d"])
m = (dt_s.dt.year == 2025) & df["st"].isin({valid_statuses_py}) & (~df["item"].isin({fee_excl_py}))
by_m = df.loc[m].groupby(dt_s.loc[m].dt.month)["amt"].sum().to_dict()
r4, r5, r6 = int(by_m.get(4, 0)), int(by_m.get(5, 0)), int(by_m.get(6, 0))
RESULT = {{"type": "boolean", "answer": bool(r4 < r5 and r5 < r6)}}
""",
        },
        # Q11: Date (`YYYY-MM` monthly format per Rulebook §9!)
        {
            "qid": f"q_{biz_id}_best_month_date",
            "as_of_date": "2025-06-30",
            "question": "Tháng nào trong quý 2/2025 cửa hàng đạt doanh thu cao nhất?",
            "think_sql": "Câu hỏi theo tháng -> type `date` với format `YYYY-MM`. Cùng doanh thu ưu tiên tháng sớm hơn.",
            "sql_code": f"""
rows = con.execute('''
    SELECT STRFTIME("Ngày đặt__date", '%Y-%m') AS ym, SUM("Thành tiền__vnd") AS rev
    FROM so_ban_hang
    WHERE "Ngày đặt__date" BETWEEN DATE '2025-04-01' AND DATE '2025-06-30'
      AND "__order_status" IN {valid_statuses_lit}
      AND "Tên hàng" NOT IN {fee_excl_list}
    GROUP BY ym
    ORDER BY rev DESC, ym ASC
    LIMIT 1
''').fetchall()
RESULT = {{"type": "date", "answer": rows[0][0]}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "__order_status" AS st, "Tên hàng" AS item FROM so_ban_hang').df()
dt_s = pd.to_datetime(df["d"])
m = (dt_s.dt.date >= date(2025, 4, 1)) & (dt_s.dt.date <= date(2025, 6, 30)) & df["st"].isin({valid_statuses_py}) & (~df["item"].isin({fee_excl_py}))
sub = df.loc[m].copy()
sub["ym"] = pd.to_datetime(sub["d"]).dt.strftime("%Y-%m")
g = sub.groupby("ym", as_index=False)["amt"].sum().sort_values(by=["amt", "ym"], ascending=[False, True])
RESULT = {{"type": "date", "answer": str(g.iloc[0]["ym"])}}
""",
        },
        # Q12: Ordered List (`list` — ranked item codes by May 2025 valid revenue DESC, tie-break code ASC)
        {
            "qid": f"q_{biz_id}_may_items_list",
            "as_of_date": "2025-06-10",
            "question": "Liệt kê mã các mặt hàng/dịch vụ chính có phát sinh doanh thu trong tháng 5/2025 theo thứ tự doanh thu giảm dần.",
            "think_sql": "Theo mục 9: liệt kê có số đo -> xếp theo doanh thu giảm dần, cùng doanh thu xếp theo `Mã hàng` tăng dần.",
            "sql_code": f"""
rows = con.execute('''
    SELECT "Mã hàng", SUM("Thành tiền__vnd") AS rev
    FROM so_ban_hang
    WHERE "Ngày đặt__date" BETWEEN DATE '2025-05-01' AND DATE '2025-05-31'
      AND "__order_status" IN {valid_statuses_lit}
      AND "Mã hàng" NOT IN ('FEE', 'SHIP')
    GROUP BY "Mã hàng"
    HAVING SUM("Thành tiền__vnd") > 0
    ORDER BY rev DESC, "Mã hàng" ASC
''').fetchall()
RESULT = {{"type": "list", "answer": [r[0] for r in rows]}}
""",
            "pd_code": f"""
df = con.execute('SELECT "Mã hàng" AS code, "Ngày đặt__date" AS d, "Thành tiền__vnd" AS amt, "__order_status" AS st FROM so_ban_hang').df()
d_col = pd.to_datetime(df["d"]).dt.date
m = (d_col >= date(2025, 5, 1)) & (d_col <= date(2025, 5, 31)) & df["st"].isin({valid_statuses_py}) & (~df["code"].isin(["FEE", "SHIP"]))
g = df.loc[m].groupby("code", as_index=False)["amt"].sum()
g = g[g["amt"] > 0].sort_values(by=["amt", "code"], ascending=[False, True])
RESULT = {{"type": "list", "answer": g["code"].astype(str).tolist()}}
""",
        },
        # Q13: Unanswerable — Untracked attribute (sales channel TikTok Shop not recorded in schema!)
        {
            "qid": f"q_{biz_id}_unans_channel",
            "as_of_date": "2025-05-31",
            "question": "Trong tháng 5/2025 có bao nhiêu đơn đặt qua kênh TikTok Shop?",
            "think_sql": "Kiểm tra schema `so_ban_hang`: không có cột kênh bán hàng (TikTok Shop/Shopee/tại quầy) -> theo mục 7 trả `unanswerable`.",
            "sql_code": """
cols = [r[0].lower() for r in con.execute("DESCRIBE so_ban_hang").fetchall()]
has_chan = any("kênh" in c or "kenh" in c or "channel" in c for c in cols)
if not has_chan:
    RESULT = {"type": "unanswerable", "reason": "Dữ liệu cửa hàng không ghi nhận cột kênh bán hàng"}
else:
    RESULT = {"type": "number", "answer": 0}
""",
            "pd_code": """
cols = [c.lower() for c in con.execute("SELECT * FROM so_ban_hang LIMIT 0").df().columns]
has_chan = any("kênh" in c or "kenh" in c or "channel" in c for c in cols)
RESULT = {"type": "unanswerable", "reason": "Không có thông tin kênh bán hàng trong sổ"} if not has_chan else {"type": "number", "answer": 0}
""",
        },
    ]

    # Add Wide 15-day HR Timesheet melting question when `bang_cham_cong` exists!
    if has_hr_sheet:
        ot_div = spec.overtime_hours_per_day_unit
        half_tok = spec.half_day_code
        qa_templates.append(
            {
                "qid": f"q_{biz_id}_wide_hr",
                "as_of_date": "2025-05-31",
                "question": "Theo bảng chấm công tháng 05/2025, tổng số ngày công quy đổi của tất cả nhân viên từ ngày 1 đến ngày 15 là bao nhiêu?",
                "think_sql": (
                    f"Bảng ngang `bang_cham_cong` có các cột ngày `'1'..'15'`. Theo rulebook ({spec.variant_id}): "
                    f"`X` = 1.0, `P` = 1.0, `{half_tok}` = 0.5, `KP` = 0.0, `TC2` = `2 / {ot_div}` công."
                ),
                "sql_code": f"""
unpivoted = con.execute('''
    UNPIVOT bang_cham_cong
    ON "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"
    INTO NAME ngay VALUE ky_hieu
''').fetchall()
total_days = 0.0
for r in unpivoted:
    v = str(r[-1]).strip()
    if v in ("X", "P"):
        total_days += 1.0
    elif v == "{half_tok}":
        total_days += 0.5
    elif v.startswith("TC"):
        total_days += float(v[2:]) / {ot_div}.0
RESULT = {{"type": "number", "answer": rt.round_2dec(total_days)}}
""",
                "pd_code": f"""
df = con.execute('SELECT * FROM bang_cham_cong').df()
day_cols = [str(i) for i in range(1, 16)]
melted = df[day_cols].melt()["value"].astype(str).str.strip()
total = 0.0
for v in melted:
    if v in ("X", "P"):
        total += 1.0
    elif v == "{half_tok}":
        total += 0.5
    elif v.startswith("TC"):
        total += float(v[2:]) / {ot_div}.0
RESULT = {{"type": "number", "answer": rt.round_2dec(total)}}
""",
            }
        )

    verified_samples: list[VerifiedSynthSample] = []
    q_jsonl_lines: list[str] = []
    a_jsonl_lines: list[str] = []

    for tpl in qa_templates:
        q_obj = {
            "id": tpl["qid"],
            "business_id": biz_id,
            "as_of_date": tpl["as_of_date"],
            "question": tpl["question"],
        }
        u_prompt = build_question_prompt(
            q_obj,
            calendar=cal,
            rulebook_text=rulebook_md, global_min_date=cb.global_min_date,
            global_max_date=cb.global_max_date,
        )

        out_sql = pool.execute(tpl["sql_code"].strip(), db_file, tpl["qid"], tpl["as_of_date"])
        out_pd = pool.execute(tpl["pd_code"].strip(), db_file, tpl["qid"], tpl["as_of_date"])

        if not (out_sql.ok and out_pd.ok and answers_equivalent(out_sql.record, out_pd.record)):
            raise RuntimeError(
                f"Synthetic verification mismatch on {tpl['qid']}:\n"
                f"SQL: ok={out_sql.ok} rec={out_sql.record} err={out_sql.error}\n"
                f"PD:  ok={out_pd.ok} rec={out_pd.record} err={out_pd.error}"
            )

        assert out_sql.record is not None
        ans_obj = {
            "id": tpl["qid"],
            "type": out_sql.record["type"],
            "answer": out_sql.record.get("answer"),
            "alias": [],
        }

        gold_sql_resp = f"<think>\n{tpl['think_sql']}\n</think>\n```python\n{tpl['sql_code'].strip()}\n```"
        gold_pd_resp = f"<think>\n{tpl['think_sql']}\n</think>\n```python\n{tpl['pd_code'].strip()}\n```"

        aud_u_prompt: str | None = None
        gold_aud_resp: str | None = None
        if "wrong_code_for_audit" in tpl:
            out_wrong = pool.execute(tpl["wrong_code_for_audit"].strip(), db_file, tpl["qid"], tpl["as_of_date"])
            aud_u_prompt = build_auditor_prompt(
                question_prompt=u_prompt,
                code_a=tpl["wrong_code_for_audit"].strip(),
                outcome_a=json.dumps(out_wrong.record, ensure_ascii=False) if out_wrong.ok else "ERROR",
                code_b=tpl["pd_code"].strip(),
                outcome_b=json.dumps(out_pd.record, ensure_ascii=False),
            )
            gold_aud_resp = (
                f"<think>\nCandidate A mắc lỗi bỏ qua quy tắc trong rulebook ({spec.variant_id}); "
                f"Candidate B tuân thủ đúng rulebook và khoảng ngày `{tpl['as_of_date']}`.\n</think>\n"
                f"```python\n{tpl['sql_code'].strip()}\n```"
            )

        q_jsonl_lines.append(json.dumps(q_obj, ensure_ascii=False))
        a_jsonl_lines.append(json.dumps(ans_obj, ensure_ascii=False))

        verified_samples.append(
            VerifiedSynthSample(
                sample_id=tpl["qid"],
                business_id=biz_id,
                domain_key=domain_key,
                rulebook_variant=spec.variant_id,
                question_obj=q_obj,
                answer_obj=ans_obj,
                sql_system_prefix=sys_sql,
                pandas_system_prefix=sys_pd,
                auditor_system_prefix=sys_aud,
                user_prompt=u_prompt,
                gold_sql_response=gold_sql_resp,
                gold_pandas_response=gold_pd_resp,
                auditor_user_prompt=aud_u_prompt,
                gold_auditor_response=gold_aud_resp,
            )
        )

    (split_dir / "world.json").write_text(json.dumps(dict(
        schema="synth_world_v1", business_id=biz_id, domain_key=domain_key, spec=asdict(spec),
        fee_name=dom["fee_name"], orders=world_orders, payments=world_payments), ensure_ascii=False), encoding="utf-8")
    (split_dir / "questions.jsonl").write_text("\n".join(q_jsonl_lines) + "\n", encoding="utf-8")
    (split_dir / "answers.jsonl").write_text("\n".join(a_jsonl_lines) + "\n", encoding="utf-8")
    return verified_samples


def build_synth_corpus(
    output_dir: str | Path,
    calendar_csv_path: str | Path,
    *,
    num_businesses: int = 30,
    base_seed: int = 20261102,
) -> Path:
    """Generate `num_businesses` unseen-domain counterfactual businesses and write verified SFT/GRPO JSONL."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cal_path = Path(calendar_csv_path)

    domain_keys = list(UNSEEN_DOMAINS.keys())
    pool = PersistentSandboxPool(max_workers=4)
    all_samples: list[VerifiedSynthSample] = []
    try:
        for i in range(num_businesses):
            dkey = domain_keys[i % len(domain_keys)]
            samples = generate_synthetic_business_and_qa(
                out_root=out_root / "businesses",
                biz_index=i + 1,
                domain_key=dkey,
                seed=base_seed + i * 17,
                calendar_csv_path=cal_path,
                pool=pool,
            )
            all_samples.extend(samples)
    finally:
        pool.close()

    corpus_path = out_root / "verified_trajectories.jsonl"
    with corpus_path.open("w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    (out_root / "corpus_meta.json").write_text(json.dumps({
        "fingerprint": synth_corpus_fingerprint(cal_path, num_businesses, base_seed),
        "num_businesses": num_businesses, "seed": base_seed, "samples": len(all_samples),
    }), encoding="utf-8")
    return corpus_path


def synth_corpus_fingerprint(calendar_csv_path: str | Path, num_businesses: int, seed: int) -> str:
    """Invalidate cached trajectories when prompts, rules, compilation, or inputs change."""
    package = Path(__file__).resolve().parents[1]
    files = [package / "agent" / "prompts.py", package / "agent" / "executor.py"]
    for folder in ("synth", "compiler", "rt"):
        files.extend(sorted((package / folder).glob("*.py")))
    digest = hashlib.sha256(f"{num_businesses}:{seed}".encode("ascii"))
    for path in files:
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    digest.update(Path(calendar_csv_path).read_bytes())
    return digest.hexdigest()
