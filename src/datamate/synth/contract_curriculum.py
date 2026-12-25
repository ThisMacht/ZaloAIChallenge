"""Focused curriculum with canonical truth independent of the production compiler.

Truth is computed from nested Python orders before dirty CSV export. Teacher
programs run through the compiler and sandbox and must match that independent
truth. A SQL/Pandas agreement alone never creates a label here.
"""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import random

from datamate.agent.executor import _run_script_in_worker
from datamate.agent.prompts import build_question_prompt
from datamate.agent.single_path import CONTRACT_GUIDE
from datamate.compiler import compile_business
from datamate.eval_pa import score_single_prediction


def build_curriculum(output: Path, *, worlds=24, seed=20261103) -> dict:
    output.mkdir(parents=True,exist_ok=False)
    corpus=[];comparisons=[]
    for index in range(worlds):
        rng=random.Random(seed+index*1009)
        orders=[]
        status_choices=['completed','cancelled','returned','delivering']
        statuses_world=status_choices+[rng.choice(status_choices) for _ in range(rng.randint(10,39))]
        rng.shuffle(statuses_world)
        for number,status in enumerate(statuses_world):
            orders.append({'id':f'DH{number:04d}','date':f'2025-05-{number%28+1:02d}',
                'status':status,'customer':rng.choice(['KH001','KH002','KH003','']),
                'amounts':[rng.randint(10,90)*1000 for _ in range(rng.randint(1,4))]})
        # Compute every label solely from the canonical world, before export.
        canonical_hash=hashlib.sha256(json.dumps(orders,sort_keys=True).encode()).hexdigest()
        for include_delivering in [False,True]:
            statuses=['completed']+(['delivering'] if include_delivering else [])
            valid=[order for order in orders if order['status'] in statuses]
            revenue=sum(sum(order['amounts']) for order in valid)
            cancelled=sum(order['status']=='cancelled' for order in orders)
            totals={}
            for order in valid:
                if order['customer']:
                    totals[order['customer']]=totals.get(order['customer'],0)+sum(order['amounts'])
            ranked=sorted(totals,key=lambda key:(-totals[key],key))[:3]
            average=int((Decimal(revenue)/len(valid)).quantize(Decimal('1'),rounding=ROUND_HALF_UP))
            rate=float((Decimal(cancelled)*100/len(orders)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
            business=f'world_{index:04d}_'+('with_delivery' if include_delivering else 'completed_only')
            split=output/business;data=split/'data'/business;data.mkdir(parents=True)
            rulebook=('Doanh thu và số đơn mặc định chỉ tính '+('đơn hoàn thành và đang giao' if include_delivering else 'đơn hoàn thành')+
                '. Đơn huỷ và trả hàng không tính. Doanh thu là tổng tiền dòng hàng. '
                'Số đơn đếm mã đơn khác nhau, không đếm dòng hàng. '
                'Khách không có mã là khách lẻ: không xếp hạng khách. Khách được xác định theo mã, mã trùng tên vẫn khác khách. '
                'Ưu tiên doanh số lớn, sau đó mã nhỏ. Trả về mã khách. '
                'Tỉ lệ huỷ = số đơn huỷ / mọi đơn, tính phần trăm làm tròn 2 chữ số. '
                'Tiền và tiền trung bình làm tròn đồng, nửa đồng làm tròn lên. '
                'Kỳ hoàn toàn ngoài ngày có dữ liệu hoặc thiếu loại thông tin bắt buộc là unanswerable, không phải 0. '
                'Ngày nằm trong kỳ thiếu một phần vẫn tính phần có dữ liệu. Không suy giá vốn từ doanh thu. '
                'Ô trống ở dòng tiếp theo cùng đơn kế thừa đầu đơn. Dòng trùng mọi ô trong cùng đơn do xuất lặp chỉ tính một lần.')
            (split/'rulebook.md').write_text(rulebook)
            (data/'README.md').write_text('Mỗi đơn có nhiều dòng sản phẩm. Mã đơn, ngày, mã khách, trạng thái được ghi ở dòng đầu nhóm. Tiền dòng đã là tiền bán; không có dữ liệu giá vốn.')
            status_labels={'completed':'Hoàn thành','cancelled':'Huỷ','returned':'Trả hàng','delivering':'Đang giao'}
            with (data/'so_ban_hang.csv').open('w',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['Mã đơn','Ngày đặt','Mã KH','Tên khách','Mã hàng','Tên hàng','Thành tiền','Trạng thái'])
                for order in orders:
                    for line,amount in enumerate(order['amounts']):
                        row=[order['id'] if line==0 else '',order['date'] if line==0 else '',
                             order['customer'] if line==0 else '',
                             ('Khách lẻ' if not order['customer'] else 'Khách trùng tên') if line==0 else '',
                             f'SP{line:02d}',f'Hàng {line}',
                             rng.choice([str(amount),f'{amount:,}'.replace(',','.')+'đ',f'{amount//1000}k']),
                             status_labels[order['status']] if line==0 else '']
                        writer.writerow(row)
                        if line==1:writer.writerow(row)  # Export duplicate, not another sale.
            compiled,_=compile_business(data,db_path=split/'business.duckdb',keep_connection=False)
            table=next(t for t in compiled.tables if t.table_name=='so_ban_hang')
            def filled(column):return column+'__ffill' if column+'__ffill' in table.shadow_columns else column
            key=filled('Mã đơn');customer=filled('Mã KH')
            filters=[{'column':'__order_status','op':'IN','value':statuses}]
            templates=[
                ('Có bao nhiêu đơn huỷ trong dữ liệu?',{'type':'number','answer':cancelled},
                 {'operation':'count','table':'so_ban_hang','grain':'entity','keys':[key],
                  'filters':[{'column':'__order_status','op':'=','value':'cancelled'}],'answer_spec':{'type':'number'}}),
                ('Tổng doanh thu của shop là bao nhiêu?',{'type':'number','answer':revenue},
                 {'operation':'sum','table':'so_ban_hang','metric_column':'Thành tiền__vnd','filters':filters,
                  'answer_spec':{'type':'number','unit':'VND'}}),
                ('Shop bán được mấy đơn?',{'type':'number','answer':len(valid)},
                 {'operation':'count','table':'so_ban_hang','grain':'entity','keys':[key],'filters':filters,'answer_spec':{'type':'number'}}),
                ('Ba khách mua nhiều tiền nhất là những ai?',{'type':'list','answer':ranked},
                 {'operation':'rank','table':'so_ban_hang','group_by':[customer],'value_column':customer,
                  'metric_column':'Thành tiền__vnd','aggregation':'SUM','tie_break':[customer],'limit':3,
                  'filters':[*filters,{'column':customer,'op':'IS NOT NULL'}, {'column':customer,'op':'!=','value':''}],
                  'answer_spec':{'type':'list','axis':'column'}}),
            ]
            common_where='"__order_status" IN ('+','.join(repr(s) for s in statuses)+')'
            escaped=key.replace('"','""')
            extra=[
                ('Giá trị trung bình mỗi đơn là bao nhiêu?',{'type':'number','answer':average},
                 {'operation':'sql','query':f'SELECT SUM("Thành tiền__vnd")/COUNT(DISTINCT "{escaped}") FROM so_ban_hang WHERE '+common_where,
                  'answer_spec':{'type':'number','unit':'VND'}}),
                ('Dữ liệu bán hàng mới nhất thuộc tháng nào?',{'type':'date','answer':'2025-05'},
                 {'operation':'sql','query':'SELECT MAX("Ngày đặt__date") FROM so_ban_hang','answer_spec':{'type':'date','period':'month'}}),
                ('Tính % đơn bị hủy của tiệm mẫu.',{'type':'percent','answer':rate},
                 {'operation':'sql','query':f'SELECT 100.0*COUNT(DISTINCT "{escaped}") FILTER(WHERE "__order_status"=\'cancelled\')/COUNT(DISTINCT "{escaped}") FROM so_ban_hang',
                  'answer_spec':{'type':'percent'}}),
            ]
            templates.extend(extra)
            from datamate.agent.prompts import build_shared_prefix_content
            prefix=build_shared_prefix_content(rulebook,compiled.dossier_markdown,mode='sql')+CONTRACT_GUIDE
            for task_index,(question,truth,task) in enumerate(templates):
                qid='q_'+hashlib.sha256((business+str(task_index)).encode()).hexdigest()[:16]
                q={'id':qid,'business_id':business,'question':question,'as_of_date':'2025-06-10'}
                code='TASK_CONTRACT='+repr(task)+'\nRESULT=rt.execute_task(con,TASK_CONTRACT)'
                outcome=_run_script_in_worker(code,str(compiled.db_path),qid,q['as_of_date'])
                reference={'id':qid,**truth}
                if not outcome.ok or score_single_prediction(outcome.record,reference)[1]!='correct':
                    raise ValueError(f'Independent canonical oracle mismatch in {business}/{task_index}: {outcome.record} != {reference}; {outcome.error}')
                corpus.append({'sample_id':qid,'world_id':index,'canonical_sha256':canonical_hash,
                    'include_delivering':include_delivering,'expected_answer':reference,
                    'oracle':'canonical Python orders and Decimal, before export',
                    'teacher_execution_verified':True,
                    'messages':[{'role':'system','content':prefix},{'role':'user','content':build_question_prompt(q,calendar=None,
                        rulebook_text=rulebook, global_min_date=compiled.global_min_date,global_max_date=compiled.global_max_date)},
                        {'role':'assistant','content':'```python\n'+code+'\n```'}]})
            comparisons.append({'world_id':index,'include_delivering':include_delivering,'revenue':revenue,'orders':len(valid)})
    path=output/'canonical_verified.jsonl'
    path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in corpus))
    manifest={'worlds':worlds,'samples':len(corpus),'seed':seed,'corpus_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'oracle':'Canonical Python/Decimal independent of compiler and teacher query',
              'counterfactual_pairs':comparisons,'group_split':'Split by world_id; paired rules and layouts stay in the same fold.'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest
