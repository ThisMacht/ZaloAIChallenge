"""Counterfactual Vietnamese Rulebook Generator for Domain & Rule-Shift Generalization.

Randomizes structural accounting & operational rules (order attribution date, delivering-order inclusion,
fee inclusion, shift hours, VIP order threshold, wide-timesheet weights) and renders a realistic
Vietnamese `rulebook.md` so SFT/GRPO models MUST read `/data/rulebook.md` dynamically at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass(frozen=True)
class RulebookSpec:
    variant_id: str
    include_delivering_in_revenue: bool  # True (default R1) vs False (counterfactual: only completed!)
    include_service_fee_in_revenue: bool  # True vs False
    morning_shift_start_hour: int  # 6 vs 7
    morning_shift_end_hour: int  # 13 vs 14 (inclusive hour, e.g. 06:00-13:59 vs 07:00-14:59)
    vip_min_orders: int  # 3 vs 4 vs 5 ("Khách sộp nhất")
    half_day_code: str  # 'N/2' or '0.5P' (= 0.5 công in HR wide timesheets)
    overtime_hours_per_day_unit: int  # 8 hours = 1.0 công quy đổi


def sample_rulebook_spec(rng: random.Random, *, counterfactual_prob: float = 0.55) -> RulebookSpec:
    """Sample either canonical R1-like defaults or a counterfactual mutated rulebook."""
    if rng.random() > counterfactual_prob:
        return RulebookSpec(
            variant_id="canonical",
            include_delivering_in_revenue=True,
            include_service_fee_in_revenue=True,
            morning_shift_start_hour=6,
            morning_shift_end_hour=13,
            vip_min_orders=3,
            half_day_code="N/2",
            overtime_hours_per_day_unit=8,
        )
    m_start = rng.choice([6, 7])
    m_end = m_start + 7  # 06..13 or 07..14
    return RulebookSpec(
        variant_id=f"cf_{rng.randint(1000, 9999)}",
        include_delivering_in_revenue=rng.choice([True, False]),
        include_service_fee_in_revenue=rng.choice([True, False]),
        morning_shift_start_hour=m_start,
        morning_shift_end_hour=m_end,
        vip_min_orders=rng.choice([2, 3, 4, 5]),
        half_day_code=rng.choice(["N/2", "1/2"]),
        overtime_hours_per_day_unit=rng.choice([8, 10]),
    )


def render_rulebook_markdown(spec: RulebookSpec, domain_section_md: str = "") -> str:
    """Render a complete Vietnamese `rulebook.md` reflecting the exact parameters of `spec`."""
    shipping = "Tính" if spec.include_delivering_in_revenue else "Loại"
    fees = "Cộng" if spec.include_service_fee_in_revenue else "Bỏ"
    afternoon = spec.morning_shift_end_hour + 1
    return f"""# Cửa hàng minh họa {spec.variant_id}

Ưu tiên yêu cầu cụ thể của người hỏi. Mốc chốt sổ là as_of_date.
Loại đơn hủy và trả khi tính doanh số. {shipping} đơn đang giao khi tính doanh số và đếm đơn.
Cộng tiền từng dòng sau giảm giá. Bỏ qua cọc, voucher cấp đơn và phí giao.
{fees} phí dịch vụ, phục vụ và thiết kế lúc tính doanh số. Đừng xếp hạng phụ phí.
Chênh lệch bằng giá trị mới trừ cũ. Tăng trưởng = 100 × chênh lệch / giá trị cũ.

| Kỳ | Quy ước tại cửa hàng mẫu |
|---|---|
| Tuần này | từ thứ hai đến hết hôm nay |
| Tuần trước | cả tuần ngay trước tuần hiện hành |
| Tháng này | từ mùng một tới hết hôm nay |
Đối chiếu cùng số ngày của tháng liền trước, giới hạn tại ngày cuối tháng.
Căn cứ giờ tạo phiếu. Ca sáng {spec.morning_shift_start_hour:02d}:00–{spec.morning_shift_end_hour:02d}:59.
Ca chiều {afternoon:02d}:00–{afternoon + 7:02d}:59.

Dùng mã khách hoặc tên chuẩn hóa nếu thiếu mã. Bỏ qua khách vãng lai và tên trống.
Khách sộp có bình quân giá trị đơn cao nhất, với tối thiểu {spec.vip_min_orders} đơn được tính.
Khi hòa, ưu tiên mã nhỏ hoặc tên đứng trước.
Dư nợ dương của từng đơn = tiền phải thu sau voucher và phí giao trừ các lần trả tới mốc chốt.
Bỏ đơn hủy, đơn COD và giao dịch sàn. Vẫn xét khoản nợ trên hàng trả.
Chấm công: X và P được 1, KP được 0, {spec.half_day_code} được 0.5.
Mỗi giờ TC cộng 1/{spec.overtime_hours_per_day_unit} công.

{domain_section_md}

Thiếu thông tin hoặc kỳ hoàn toàn ngoài sổ: unanswerable. Nếu giao nhau, tính phần có số liệu.
Làm tròn half-up tới đồng đối với tiền, tới hai số lẻ cho tỷ lệ và bình quân khác.
"""
