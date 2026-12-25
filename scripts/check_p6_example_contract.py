"""CPU world-level counterexamples for a supported P6 unit-conversion example shape.

Research only: this does not filter the bank or approve an inference candidate.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,''):
    sys.path[:0]=[str(ROOT),str(ROOT/'src')]

import duckdb
from datamate.agent.executor import PersistentSandboxPool
from datamate.agent.exemplars import load_bank
from datamate.agent.question_categories import normalize


def probe_example(example):
    """Base quantities are canonical world facts; stored units are a separate encoding."""
    today=date.fromisoformat(example['as_of_date'])
    prior_monday=today-timedelta(days=today.weekday()+7)
    cases=[
        ('base_units',[('fixture_A',10,'chai',10),('fixture_B',20,'gói',20)],
         [('fixture_A','lốc',6.,'chai')]),
        ('large_unit_control',[('fixture_A',5,'lốc',30),('fixture_B',20,'gói',20)],
         [('fixture_A','lốc',6.,'chai')]),
        ('multiple_conversion_rows',[('fixture_A',1,'lốc',6),('fixture_A',1,'thùng',24),('fixture_B',35,'gói',35)],
         [('fixture_A','lốc',6.,'chai'),('fixture_A','thùng',24.,'chai')]),
        ('no_conversion_control',[('fixture_A',10,'chai',10),('fixture_B',20,'gói',20)],[])]
    results=[]
    with tempfile.TemporaryDirectory() as temporary:
        pool=PersistentSandboxPool(max_workers=1)
        try:
            for name,world,conversion in cases:
                totals={}
                for product,quantity,unit,base_quantity in world:
                    totals[product]=totals.get(product,0)+base_quantity
                expected=sorted(totals,key=lambda key:(-totals[key],key))[0]
                path=Path(temporary)/(name+'.duckdb')
                with duckdb.connect(str(path)) as con:
                    con.execute('''CREATE TABLE don_hang_chi_tiet("Tên sản phẩm" VARCHAR,"Số lượng sản phẩm__qty" DOUBLE,"Đơn vị tính" VARCHAR,"Ngày đặt hàng__date" DATE,"__order_status" VARCHAR)''')
                    con.execute('''CREATE TABLE danh_sach_quy_doi("Tên sản phẩm" VARCHAR,"Đơn vị quy đổi" VARCHAR,"Tỉ lệ quy đổi__qty" DOUBLE,"Đơn vị cơ bản" VARCHAR)''')
                    con.executemany('INSERT INTO don_hang_chi_tiet VALUES(?,?,?,?,?)',
                        [(p,q,u,prior_monday,'completed') for p,q,u,_ in world])
                    if conversion:con.executemany('INSERT INTO danh_sach_quy_doi VALUES(?,?,?,?)',conversion)
                outcome=pool.execute(example['code'],path,'q_fixture',today.isoformat())
                results.append(dict(fixture=name,world=world,conversion=conversion,world_totals=totals,
                    expected_winner=expected,record=outcome.record,error=outcome.error,
                    passes=bool(outcome.ok and outcome.record['type']=='string' and outcome.record['answer']==expected)))
        finally:pool.close()
    return results


def check_bank(path,digest):
    bank=load_bank(path,digest)
    supported=[e for e in bank['examples'] if e['category']=='ranking'
        and any(word in normalize(e['question']) for word in ('tuan roi','tuan truoc'))
        and 'LEFT JOIN' in e['code'] and 'Tỉ lệ quy đổi__qty' in e['code']
        and {'don_hang_chi_tiet','danh_sach_quy_doi'}<=set(e['source_schema'])]
    if not supported:
        raise ValueError('No supported previous-week conversion-ranking examples; no qualification claim')
    checks=[dict(example_id=e['example_id'],source_code_sha256=hashlib.sha256(e['code'].encode()).hexdigest(),
        source_code_modified=False,fixtures=probe_example(e)) for e in supported]
    failed=sum(not all(f['passes'] for f in e['fixtures']) for e in checks)
    return dict(schema='p6_example_contract_probe_v1',bank_sha256=digest,bank_examples=len(bank['examples']),
        tested_examples=len(checks),untested_examples=len(bank['examples'])-len(checks),failed_examples=failed,
        decision='BANK_HAS_FALSIFIED_EXAMPLES' if failed else 'NO_FAILURE_IN_SUPPORTED_FIXTURES',checks=checks,
        model_calls=0,reference_answers_read=0,
        limitation='Four unit/join fixtures only; not full-bank certification, rulebook portability proof, or an inference blacklist.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,required=True)
    parser.add_argument('--bank-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError('Preserve the prior contract report; use a fresh path')
    result=check_bank(args.bank,args.bank_sha256)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))


if __name__=='__main__':main()
