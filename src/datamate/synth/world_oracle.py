"""Independent answers computed from canonical synthetic world facts (before dirty export/compilation).

Never reads the compiled database, SQL or Pandas programs. Shares only output formatting helpers from `rt`.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any

from datamate.rt import pct_change, round_2dec, round_vnd


def _d(text: str) -> date:
    return date.fromisoformat(text)


class WorldOracle:
    def __init__(self, world: dict[str, Any]):
        self.w, self.spec = world, world['spec']
        valid = {'completed', 'delivering'} if self.spec['include_delivering_in_revenue'] else {'completed'}
        self.valid = valid

    def _revenue_lines(self, start: str, end: str):
        """Revenue lines (§1): valid status, no ship, fee only when the variant counts it."""
        lo, hi = _d(start), _d(end)
        for o in self.w['orders']:
            if o['status'] in self.valid and lo <= _d(o['date']) <= hi:
                for line in o['lines']:
                    if line['kind'] == 'ship' or (line['kind'] == 'fee' and not self.spec['include_service_fee_in_revenue']):
                        continue
                    yield o, line

    def revenue(self, start: str, end: str) -> int:
        return sum(line['amount'] for _, line in self._revenue_lines(start, end))

    def answer(self, template: str, as_of: str) -> dict[str, Any] | None:
        s = self.spec
        if template == 'rev_may':
            return dict(type='number', answer=round_vnd(self.revenue('2025-05-01', '2025-05-25')))
        if template == 'mtd_pct':
            pct = pct_change(self.revenue('2025-05-01', '2025-05-20'), self.revenue('2025-04-01', '2025-04-20'))
            return dict(type='unanswerable') if pct is None else dict(type='percent', answer=pct)
        if template == 'shift_diff':
            morning = afternoon = 0
            for o, line in self._revenue_lines('2025-05-01', '2025-05-31'):
                if s['morning_shift_start_hour'] <= o['hour'] <= s['morning_shift_end_hour']:
                    morning += line['amount']
                elif s['morning_shift_end_hour'] + 1 <= o['hour'] <= s['morning_shift_end_hour'] + 8:
                    afternoon += line['amount']
            return dict(type='number', answer=round_vnd(afternoon - morning))
        if template == 'avg_qty_2dec':
            per_order = defaultdict(float)
            for o in self.w['orders']:
                if o['status'] in self.valid and _d('2025-04-01') <= _d(o['date']) <= _d('2025-04-30'):
                    for line in o['lines']:
                        if line['kind'] == 'item':
                            per_order[o['oid']] += line['qty']
            return dict(type='number', answer=round_2dec(sum(per_order.values()) / len(per_order)))
        if template in ('top3_table', 'may_items_list'):
            start, end = (('2025-04-01', as_of) if template == 'top3_table' else ('2025-05-01', '2025-05-31'))
            qty, rev, name = defaultdict(float), defaultdict(int), {}
            for o in self.w['orders']:
                if o['status'] in self.valid and _d(start) <= _d(o['date']) <= _d(end):
                    for line in o['lines']:
                        if line['kind'] == 'item':
                            qty[line['code']] += line['qty']; rev[line['code']] += line['amount']
                            name[line['code']] = line['name']
            ranked = sorted(rev, key=lambda c: (-rev[c], c))
            if template == 'may_items_list':
                return dict(type='list', answer=ranked)
            rows = [[name[c], int(qty[c]) if float(qty[c]).is_integer() else round_2dec(qty[c]), round_vnd(rev[c])]
                    for c in ranked[:3]]
            return dict(type='table', answer=dict(columns=['ten_hang', 'tong_so_luong', 'doanh_thu'], rows=rows))
        if template == 'partial_cov_ans':
            return dict(type='number', answer=round_vnd(self.revenue('2025-01-01', as_of)))
        if template in ('unans_date', 'unans_channel'):
            return dict(type='unanswerable')
        if template == 'debt_table':
            paid = defaultdict(int)
            for p in self.w['payments']:
                if _d(p['date']) <= _d(as_of):
                    paid[p['oid']] += p['amount']
            debt = defaultdict(int)
            for o in self.w['orders']:
                if (o['pay'] == 'Ghi nợ' and o['status'] != 'cancelled' and o['customer_code']
                        and _d(o['date']) <= _d(as_of)):
                    rem = max(sum(line['amount'] for line in o['lines']) - paid[o['oid']], 0)
                    if rem > 0:
                        debt[o['customer_code']] += rem
            rows = [[c, round_vnd(v)] for c, v in sorted(debt.items(), key=lambda kv: (-kv[1], kv[0]))]
            return dict(type='table', answer=dict(columns=['ma_kh', 'con_no'], rows=rows))
        if template == 'vip_cust':
            orders = defaultdict(list)
            for o, line in self._revenue_lines('1900-01-01', as_of):
                if o['customer_code']:
                    orders[o['customer_code']].append((o['oid'], line['amount']))
            stats = {}
            for c, lines in orders.items():
                per = defaultdict(int)
                for oid, amount in lines:
                    per[oid] += amount
                if len(per) >= s['vip_min_orders']:
                    stats[c] = sum(per.values()) / len(per)
            if not stats:
                return dict(type='unanswerable')
            return dict(type='string', answer=sorted(stats, key=lambda c: (-stats[c], c))[0])
        if template in ('trend_bool', 'best_month_date'):
            months = {m: self.revenue(f'2025-{m:02d}-01', f'2025-{m:02d}-{30 if m in (4, 6) else 31}') for m in (4, 5, 6)}
            if template == 'trend_bool':
                return dict(type='boolean', answer=months[4] < months[5] < months[6])
            best = sorted(months, key=lambda m: (-months[m], m))[0]
            return dict(type='date', answer=f'2025-{best:02d}')
        return None  # not covered (e.g. HR timesheet marks are not recorded)
