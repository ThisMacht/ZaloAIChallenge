"""Synthetic structural curriculum, isolated from inference and the legacy corpus.

Answers use pre-export facts; SQL teachers use only the compiled export.
Finite, explicitly rendered policies are simulation rules, not a rulebook parser.
"""
from __future__ import annotations

import csv
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import random
import sqlite3

from datamate.synth.domain_generator import UNSEEN_DOMAINS, _dirty_money

METRICS = ('order_count', 'line_count', 'cancel_count', 'cancel_rate', 'order_growth',
           'base_quantity', 'received_quantity', 'order_amount')
LAYOUTS = ('flat_csv', 'continuation_csv', 'header_detail_csv', 'header_detail_sqlite')
POLICIES = ('include_order', 'exclude_order', 'include_received', 'exclude_received')
VI = dict(oid='Mã đơn', booked='Ngày đặt', received='Ngày giao', status='Trạng thái',
          total='Tổng tiền', lid='Mã dòng', product='Mã hàng', name='Tên hàng',
          unit='ĐVT', qty='Số lượng', amount='Thành tiền', factor='Hệ số quy đổi')
EN = dict(oid='order_id', booked='order_date', received='delivery_date', status='order_status',
          total='total_price', lid='line_id', product='product_code', name='product_name',
          unit='unit', qty='quantity', amount='line_amount', factor='conversion_qty')


def make_world(seed: int, domain: str) -> dict:
    rng = random.Random(seed)
    products = UNSEEN_DOMAINS[domain]['items'][:3]
    units = [dict(product=code, unit=u, factor=f)
             for k,(code,_,unit,_) in enumerate(products)
             for u,f in [(unit,1),('gói lớn',2+k),('kiện',6+2*k),('thùng lớn',12+4*k)]]
    orders = []
    for i in range(rng.randint(18,32)):
        # Unequal boundary quantities make wrong-event mutants observable.
        anchors = [date(2025,4,30),date(2025,5,31),date(2025,5,10),date(2025,5,5),date(2025,5,6),date(2025,4,10)]
        booked = anchors[i] if i<len(anchors) else date(2025,rng.choice([4,5]),rng.randint(1,25))
        received = booked + timedelta(days=3)
        status = ['completed','completed','completed','cancelled','delivering','completed'][i] if i<6 else rng.choices(
            ['completed','delivering','cancelled','returned'],weights=[.6,.15,.15,.1])[0]
        lines = []
        for j in range(2+i%2):
            code, name, base_unit, price = products[j]
            choices = [u for u in units if u['product']==code]
            sold_unit = choices[2] if i<3 and j==0 else rng.choice(choices)
            factor = sold_unit['factor']
            qty = rng.randint(100, 140) if i == 0 else rng.randint(10, 30) if i == 1 else rng.randint(1, 5)
            if j == 1:
                qty = Decimal(qty) + Decimal('.5')
            base = Decimal(qty)*factor
            unknown = seed % 2 == 1 and i == 1 and j == 0
            unit = 'chưa rõ quy cách' if unknown else sold_unit['unit']
            lines.append(dict(lid=f'L{i:03d}_{j}', product=code, name=name, unit=unit,
                qty=str(qty), base_qty=None if unknown else str(base), amount=int(base*price)))
        orders.append(dict(oid=f'O{i:03d}', booked=booked.isoformat(), received=received.isoformat(),
                           status=status, amount=sum(l['amount'] for l in lines), lines=lines))
    return dict(schema='p7_structural_world_v1', seed=seed, domain=domain, units=units, orders=orders,
                target_product=products[0][0],target_name=products[0][1],target_base_unit=products[0][2])


def oracle(world: dict, metric: str, policy: str) -> dict:
    """No SQL, compiler output, conversion-table lookup or shared metric helper."""
    if policy not in POLICIES or metric not in METRICS:
        raise ValueError('Unsupported structural oracle request')
    field = 'received' if policy.endswith('received') else 'booked'
    statuses = {'completed', 'delivering'} if policy.startswith('include') else {'completed'}
    period = lambda o, month, f=field: o[f].startswith('2025-'+month+'-')
    valid = [o for o in world['orders'] if o['status'] in statuses and period(o, '05')]
    all_orders = [o for o in world['orders'] if period(o, '05')]
    kind = 'number'
    if metric == 'order_count': value = len(valid)
    elif metric == 'line_count': value = sum(len(o['lines']) for o in valid)
    elif metric == 'cancel_count': value = sum(o['status']=='cancelled' for o in all_orders)
    elif metric in ('cancel_rate', 'order_growth'):
        kind = 'percent'
        numerator, denominator = (sum(o['status']=='cancelled' for o in all_orders), len(all_orders))
        if metric == 'order_growth':
            denominator = sum(o['status'] in statuses and period(o, '04') for o in world['orders'])
            numerator = len(valid)-denominator
        if not denominator: return dict(type='unanswerable')
        value = Decimal(numerator)*100/Decimal(denominator)
    elif metric == 'order_amount': value = sum(o['amount'] for o in valid)
    else:
        if metric == 'received_quantity':
            valid = [o for o in world['orders'] if o['status'] in statuses and period(o, '05', 'received')]
        quantities = [l['base_qty'] for o in valid for l in o['lines'] if l['product']==world['target_product']]
        if None in quantities: return dict(type='unanswerable')
        value = sum((Decimal(q) for q in quantities), Decimal(0))
    rounded = Decimal(value).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
    return dict(type=kind, answer=int(rounded) if rounded == rounded.to_integral_value() else float(rounded))


def write_business(world: dict, destination: Path, layout: str, policy: str) -> dict:
    if layout not in LAYOUTS or policy not in POLICIES:
        raise ValueError('Unsupported export layout/policy')
    destination.mkdir(parents=True, exist_ok=False)
    c = EN if layout.endswith('sqlite') else VI
    flat = layout in ('flat_csv', 'continuation_csv')
    rng = random.Random(world['seed'])
    header_roles = ['oid','booked','received','status','total']
    line_roles = ['oid','lid','product','name','unit','qty','amount']
    header_rows, line_rows, flat_rows = [], [], []
    statuses = dict(completed='hoàn thành', delivering='đang giao', cancelled='đã hủy', returned='trả hàng')
    for order in world['orders']:
        h = [order['oid'], order['booked'], order['received'], statuses[order['status']], _dirty_money(order['amount'],rng)]
        header_rows.append(h)
        for j,line in enumerate(order['lines']):
            l = [order['oid'],line['lid'],line['product'],line['name'],line['unit'],line['qty'],_dirty_money(line['amount'],rng)]
            line_rows.append(l)
            meta = list(h)
            if layout == 'continuation_csv' and j:
                meta[:4] = ['']*4
            flat_rows.append(meta+l[1:])
    tables = ({'sales':(header_roles+line_roles[1:],flat_rows)} if flat else
              {'orders':(header_roles,header_rows),'lines':(line_roles,line_rows)})
    tables['units'] = (['product','unit','factor'], [[u['product'],u['unit'],u['factor']] for u in world['units']])
    descriptions = dict(oid='mã đơn',booked='ngày đặt hàng',received='ngày giao hàng',status='trạng thái đơn',
        total='tổng tiền toàn đơn; lặp trên dòng hàng, chỉ cộng một lần theo mã đơn',lid='mã dòng hàng duy nhất',
        product='mã sản phẩm',name='tên sản phẩm',unit='đơn vị của số lượng đang ghi',qty='số lượng theo đơn vị của dòng',
        amount='thành tiền dòng đã tính đúng quy cách',factor='hệ số quy đổi sang đơn vị cơ bản; không có dòng nghĩa là chưa biết')
    readme = [f"# {UNSEEN_DOMAINS[world['domain']]['title']}",
        'Dữ liệu synthetic đầy đủ 01/04/2025–30/06/2025. Mã đơn duy nhất trong toàn business.',
        'Dòng trống mã đơn/ngày/trạng thái nối tiếp đơn ngay trước, không phải đơn mới.',
        'Đơn vị cơ bản theo sản phẩm; quy đổi phải tra cả mã sản phẩm và đơn vị. Thiếu hệ số: unknown, không mặc định 1.',
        'Không có thuế, chiết khấu, ship hoặc phí; tổng đơn bằng tổng thành tiền các dòng.']
    conn = sqlite3.connect(destination/'pos.sqlite') if layout.endswith('sqlite') else None
    try:
        for name,(roles,rows) in tables.items():
            filename = 'pos.sqlite' if conn else name+'.csv'
            readme.append(f'## Cột trong `{filename}` — bảng `{name}`')
            readme.extend(f'- **{c[r]}**: {descriptions[r]}' for r in roles)
            if conn:
                columns = ','.join('"'+c[r]+'" TEXT' for r in roles)
                conn.execute(f'CREATE TABLE {name} ({columns})')
                conn.executemany(f'INSERT INTO {name} VALUES ({",".join("?" for _ in roles)})',
                                 [[str(v) for v in row] for row in rows])
            else:
                with (destination/filename).open('w',newline='',encoding='utf-8-sig') as f:
                    w=csv.writer(f);w.writerow([c[r] for r in roles]);w.writerows(rows)
        if conn: conn.commit()
    finally:
        if conn: conn.close()
    (destination/'README.md').write_text('\n\n'.join(readme)+'\n')
    valid = 'hoàn thành và đang giao' if policy.startswith('include') else 'chỉ hoàn thành; không tính đang giao'
    basis = 'ngày giao' if policy.endswith('received') else 'ngày đặt'
    rules = f'''# Luật synthetic hiện hành
| Luật | Mặc định |
| Đơn hợp lệ, số đơn, số lượng bán, tổng tiền đơn | {valid}; loại hủy và trả hàng. |
| Đơn thuộc kỳ nào | theo {basis}; câu hỏi ghi rõ theo ngày giao thì dùng ngày giao. |
| Tỷ lệ huỷ | đơn hủy / tất cả đơn trong kỳ, gồm cả hủy và trả, nhân 100; không phải tăng trưởng. |
| Tăng trưởng | (kỳ này - kỳ trước) / kỳ trước nhân 100. |
| Rỗng hoặc thiếu quy đổi cần thiết | tỷ lệ mẫu số 0 hoặc thiếu hệ số: unanswerable, không đoán hệ số 1. |
| Dòng nối tiếp | ô mã/ngày/trạng thái trống thuộc đơn ngay trước. Mỗi mã dòng là một dòng hàng. |
| Đáp án | số lượng/tỷ lệ làm tròn half-up 2 chữ số; tiền VND nguyên. |
'''
    (destination.parent/'rulebook.md').write_text(rules)
    (destination.parent/'world.json').write_text(json.dumps(world,ensure_ascii=False,sort_keys=True))
    return dict(columns=c,header='sales' if flat else 'orders',lines='sales' if flat else 'lines',flat=flat,
                layout=layout,policy=policy,rulebook=rules,target_product=world['target_product'])


def relations(compiled, binding: dict) -> dict[str,str]:
    """Teachers bind their own exported schema; no oracle or answer enters SQL."""
    tables = {t.table_name:t for t in compiled.tables}
    c,policy = binding['columns'],binding['policy']
    quote = lambda s:'"'+s.replace('"','""')+'"'
    def col(table,role,suffix=''):
        names = set(tables[table].raw_columns)|set(tables[table].shadow_columns)
        raw = c[role]
        name = raw+suffix
        if not suffix and raw+'__ffill' in names: name=raw+'__ffill'
        if name not in names: raise ValueError(f'Unresolved teacher binding {table}.{name}')
        return quote(name)
    h,l = binding['header'],binding['lines']
    attributes = [(col(h,'booked','__date'),'d'),(col(h,'received','__date'),'delivered'),
                  ('__order_status','status'),(col(h,'total','__vnd'),'amount')]
    header = 'SELECT '+col(h,'oid')+' AS id, '+', '.join(
        f'{"MAX("+value+")" if binding["flat"] else value} AS {alias}' for value,alias in attributes)+f' FROM {quote(h)}'
    if binding['flat']:
        header += ' GROUP BY '+col(h,'oid')
    line = 'SELECT '+', '.join([f'{col(l,"oid")} AS oid',f'{col(l,"product")} AS product',
        f'{col(l,"lid")} AS lid',f'{col(l,"unit")} AS unit',f'{col(l,"qty","__qty")} AS qty',
        f'{col(l,"amount","__vnd")} AS amount'])+f' FROM {quote(l)}'
    unit = f'SELECT {col("units","product")} AS product, {col("units","unit")} AS unit, {col("units","factor","__qty")} AS factor FROM units'
    raw_header = 'SELECT '+col(h,'oid')+' AS id, '+', '.join(f'{v} AS {a}' for v,a in attributes)+f' FROM {quote(h)}'
    return dict(header=header,line=line,unit=unit,raw_header=raw_header)


def programs(compiled, binding: dict) -> tuple[dict, dict]:
    """Teachers bind their own exported schema; no oracle answers are consulted."""
    normalized = relations(compiled,binding)
    header,line,unit = (normalized[k] for k in ('header','line','unit'))
    policy = binding['policy']
    day = 'h.delivered' if policy.endswith('received') else 'h.d'
    valid = "h.status IN ('completed','delivering')" if policy.startswith('include') else "h.status='completed'"
    window = lambda d:f"{d} BETWEEN DATE '2025-05-01' AND DATE '2025-05-31'"
    prefix = f'WITH h AS ({header}) '
    joined = f'WITH h AS ({header}), l AS ({line}) '
    converted = f'WITH h AS ({header}), l AS ({line}), u AS ({unit}) '
    lines_from = ' FROM h JOIN l ON h.id=l.oid'
    qty_from = lines_from+' LEFT JOIN u ON l.product=u.product AND l.unit=u.unit'
    product = "'"+binding['target_product'].replace("'","''")+"'"
    def scalar(query,kind='number'):
        return f'q={query!r}\nv=con.execute(q).fetchone()[0]\nRESULT={{"type":{kind!r},"answer":v}}'
    teachers = dict(order_count=scalar(prefix+f'SELECT COUNT(*) FROM h WHERE {window(day)} AND {valid}'),
        line_count=scalar(joined+f'SELECT COUNT(*){lines_from} WHERE {window(day)} AND {valid}'),
        cancel_count=scalar(prefix+f"SELECT COUNT(*) FROM h WHERE {window(day)} AND h.status='cancelled'"),
        order_amount=scalar(prefix+f'SELECT COALESCE(SUM(h.amount),0) FROM h WHERE {window(day)} AND {valid}'))
    rate_query = prefix+f"SELECT COUNT(*),COUNT(*) FILTER(WHERE h.status='cancelled') FROM h WHERE {window(day)}"
    teachers['cancel_rate'] = f'q={rate_query!r}\nn,c=con.execute(q).fetchone()\nRESULT={{"type":"unanswerable"}} if n==0 else {{"type":"percent","answer":rt.round_2dec(100*c/n)}}'
    growth_query = prefix+f"SELECT COUNT(*) FILTER(WHERE {window(day)}),COUNT(*) FILTER(WHERE {day} BETWEEN DATE '2025-04-01' AND DATE '2025-04-30') FROM h WHERE {valid}"
    teachers['order_growth'] = f'q={growth_query!r}\nc,p=con.execute(q).fetchone()\nv=rt.pct_change(c,p)\nRESULT={{"type":"unanswerable"}} if v is None else {{"type":"percent","answer":v}}'
    for metric,field in [('base_quantity',day),('received_quantity','h.delivered')]:
        product = "'"+binding['target_product'].replace("'","''")+"'"
        query = converted+f'SELECT COALESCE(SUM(l.qty*u.factor),0),COUNT(*) FILTER(WHERE u.factor IS NULL){qty_from} WHERE {window(field)} AND {valid} AND l.product={product}'
        teachers[metric] = f'q={query!r}\nv,missing=con.execute(q).fetchone()\nRESULT={{"type":"unanswerable"}} if missing else {{"type":"number","answer":rt.round_2dec(v)}}'
    mutants = {
        'row_count_instead_orders':('order_count',teachers['line_count']),
        'raw_qty_without_conversion':('base_quantity',teachers['base_quantity'].replace('l.qty*u.factor','l.qty').replace('u.factor IS NULL','FALSE')),
        'header_sum_after_line_join':('order_amount',scalar(joined+f'SELECT COALESCE(SUM(h.amount),0){lines_from} WHERE {window(day)} AND {valid}')),
        'wrong_event_date':('received_quantity',teachers['received_quantity'].replace("h.delivered BETWEEN","h.d BETWEEN")),
        'growth_instead_rate':('cancel_rate',teachers['cancel_rate'].replace('rt.round_2dec(100*c/n)','rt.pct_change(c,n)'))}
    return teachers,mutants


def questions(world: dict) -> dict[str,str]:
    period = 'trong tháng 5/2025'
    target = f"mã {world['target_product']} ({world['target_name']})"
    return dict(order_count=f'Có bao nhiêu đơn hợp lệ {period}?',
        line_count=f'Có bao nhiêu dòng hàng của đơn hợp lệ {period}?',
        cancel_count=f'Có bao nhiêu đơn bị huỷ {period}?',
        cancel_rate=f'Tỷ lệ đơn bị huỷ {period} là bao nhiêu phần trăm?',
        order_growth='Tính % biến động lượng đơn hợp lệ từ tháng 4 sang tháng 5 năm 2025.',
        base_quantity=f'Tổng số lượng hàng {target} bán quy về đơn vị cơ bản {period} là bao nhiêu?',
        received_quantity=f'Tổng số lượng hàng {target} quy về đơn vị cơ bản của đơn hợp lệ theo ngày giao {period} là bao nhiêu?',
        order_amount=f'Tổng tiền các đơn hợp lệ {period} là bao nhiêu đồng?')
