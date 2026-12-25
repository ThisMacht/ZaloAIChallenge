import random

from datamate.rt import parse_vn_money
from datamate.synth.domain_generator import _dirty_money
from datamate.synth.world_oracle import WorldOracle


def test_dirty_money_export_is_lossless():
    rng = random.Random(7)
    for val in [32625, 1291150, 100050, 999_950, 12_345_678, 30_000, 2_500_000]:
        for _ in range(60):
            assert parse_vn_money(_dirty_money(val, rng)) == val


def _world(**spec):
    base = dict(variant_id='t', include_delivering_in_revenue=True, include_service_fee_in_revenue=False,
                morning_shift_start_hour=6, morning_shift_end_hour=13, vip_min_orders=2,
                half_day_code='N/2', overtime_hours_per_day_unit=8)
    base.update(spec)
    item = lambda code, amt, qty=1: dict(code=code, name=code.lower(), qty=qty, amount=amt, kind='item')
    orders = [
        dict(oid='O1', date='2025-05-02', hour=9, status='completed', pay='Ghi nợ', customer_code='KH1', walkin=False,
             lines=[item('A', 100), dict(code='FEE', name='fee', qty=1, amount=30, kind='fee'),
                    dict(code='SHIP', name='Phí ship', qty=1, amount=25, kind='ship')]),
        dict(oid='O2', date='2025-05-03', hour=15, status='delivering', pay='Tiền mặt', customer_code='KH1', walkin=False,
             lines=[item('B', 200, 2)]),
        dict(oid='O3', date='2025-05-04', hour=15, status='cancelled', pay='Ghi nợ', customer_code='KH2', walkin=False,
             lines=[item('A', 999)]),
    ]
    return dict(spec=base, orders=orders, payments=[dict(oid='O1', date='2025-05-10', amount=55)])


def test_oracle_revenue_respects_rule_variants():
    assert WorldOracle(_world()).answer('rev_may', '2025-05-25')['answer'] == 300
    assert WorldOracle(_world(include_delivering_in_revenue=False)).answer('rev_may', '2025-05-25')['answer'] == 100
    assert WorldOracle(_world(include_service_fee_in_revenue=True)).answer('rev_may', '2025-05-25')['answer'] == 330
    assert WorldOracle(_world()).answer('shift_diff', '2025-06-15')['answer'] == 100


def test_oracle_debt_includes_ship_and_excludes_cancelled_and_later_payments():
    rows = WorldOracle(_world()).answer('debt_table', '2025-05-09')['answer']['rows']
    assert rows == [['KH1', 155]]
    assert WorldOracle(_world()).answer('debt_table', '2025-05-10')['answer']['rows'] == [['KH1', 100]]
    assert WorldOracle(_world()).answer('wide_hr', '2025-05-10') is None
