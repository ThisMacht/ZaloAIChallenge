"""Canonical-world supervision for executable JSON actions, with grouped splits."""
from __future__ import annotations

import calendar
from collections import Counter
import csv
from datetime import date,timedelta
from decimal import Decimal,ROUND_HALF_UP
import hashlib
import io
import json
from pathlib import Path
import random

from datamate.agent.action_agent import action_prefix,action_question,action_script
from datamate.agent.executor import _run_script_in_worker
from datamate.compiler import compile_business
from datamate.eval_pa import score_single_prediction


def build_action_curriculum(output: Path,*,worlds=100,seed=20261103):
    if worlds<5:raise ValueError('At least five worlds are needed for grouped validation')
    output.mkdir(parents=True,exist_ok=False);samples=[];world_metadata=[]
    coverage_quote='Kỳ hoàn toàn ngoài khoảng ngày của nguồn giao dịch là unanswerable, không phải số 0.'
    missing_quote='Nếu thiếu dữ liệu bắt buộc và không có quy tắc suy ra thì trả unanswerable.'
    for index in range(worlds):
        rng=random.Random(seed+index*1009)
        year=rng.choice([2024,2025,2026]);month=rng.randint(1,12);last=calendar.monthrange(year,month)[1]
        start=date(year,month,1);asof=date(year,month,last)+timedelta(days=10)
        order_col=rng.choice(['Mã đơn','Mã hóa đơn','Mã đơn hàng'])
        day_col=rng.choice(['Ngày đặt','Ngày bán','Ngày giao dịch'])
        customer_col=rng.choice(['Mã KH','Mã khách','customer_id'])
        amount_col=rng.choice(['Thành tiền','Tổng tiền','amount'])
        status_col=rng.choice(['Trạng thái','status','Trạng thái đơn'])
        table_name=rng.choice(['so_ban_hang','sales','transaction_ledger'])
        has_cost=index%2==0;cost_col='Giá vốn dòng'
        status_values=['completed','cancelled','returned','delivering']
        statuses=status_values+[rng.choice(status_values) for _ in range(rng.randint(10,39))];rng.shuffle(statuses)
        orders=[]
        for number,status in enumerate(statuses):
            amounts=[rng.randint(10,90)*1000 for _ in range(rng.randint(1,4))]
            orders.append({'id':f'DH{number:04d}','date':date(year,month,number%last+1).isoformat(),
                'status':status,'customer':rng.choice(['KH001','KH002','KH003','']),
                'amounts':amounts,'costs':[rng.randint(4,80)*1000 for _ in amounts]})
        if not any(o['status']=='completed' and o['customer'] for o in orders):
            next(o for o in orders if o['status']=='completed')['customer']='KH001'
        canonical_sha=hashlib.sha256(json.dumps(orders,sort_keys=True).encode()).hexdigest()
        threshold=rng.randint(5,60)
        truths={}
        for include_delivery in [False,True]:
            allowed=['completed']+(['delivering'] if include_delivery else [])
            valid=[o for o in orders if o['status'] in allowed]
            revenue=sum(sum(o['amounts']) for o in valid)
            cancelled=sum(o['status']=='cancelled' for o in orders)
            rate=float((Decimal(cancelled)*100/len(orders)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
            average=int((Decimal(revenue)/len(valid)).quantize(Decimal('1'),rounding=ROUND_HALF_UP))
            customer_totals={}
            for order in valid:
                if order['customer']:customer_totals[order['customer']]=customer_totals.get(order['customer'],0)+sum(order['amounts'])
            ranked=sorted(customer_totals,key=lambda key:(-customer_totals[key],key))[:3]
            profit=sum(sum(o['amounts'])-sum(o['costs']) for o in valid) if has_cost else None
            truths[include_delivery]=(allowed,valid,revenue,cancelled,rate,average,customer_totals,ranked,threshold,profit)
        # The paired policies see byte-identical dirty exports.
        buffer=io.StringIO();writer=csv.writer(buffer)
        writer.writerow([order_col,day_col,customer_col,'Tên hàng',amount_col,status_col]+([cost_col] if has_cost else []))
        labels={'completed':rng.choice(['Hoàn thành','completed']), 'cancelled':rng.choice(['Hủy','cancelled']),
                'returned':rng.choice(['Trả hàng','returned']),'delivering':rng.choice(['Đang giao','delivering'])}
        for order in orders:
            for line,amount in enumerate(order['amounts']):
                money=rng.choice([str(amount),f'{amount:,}'.replace(',','.')+'đ',str(amount//1000)+'k'])
                row=[order['id'] if line==0 else '',order['date'] if line==0 else '',
                     order['customer'] if line==0 else '',f'Hàng {line}',money,labels[order['status']] if line==0 else '']
                if has_cost:row.append(str(order['costs'][line]))
                writer.writerow(row)
                if line==1:writer.writerow(row)
        raw_csv=buffer.getvalue();export_sha=hashlib.sha256(raw_csv.encode()).hexdigest()
        world_split='validation' if index%5==0 else 'train'
        for include_delivery in [False,True]:
            allowed,valid,revenue,cancelled,rate,average,customer_totals,ranked,threshold,profit=truths[include_delivery]
            variant=output/f'world_{index:04d}_{int(include_delivery)}';business=variant/'data'/'synthetic_business';business.mkdir(parents=True)
            (business/(table_name+'.csv')).write_text(raw_csv)
            readme=('Mỗi đơn có nhiều dòng hàng. Mã, ngày, khách và trạng thái nằm ở đầu nhóm. Tiền là tiền của từng dòng. '+
                    ('Có dữ liệu giá vốn từng dòng.' if has_cost else 'Không có dữ liệu giá vốn của hàng bán.'))
            (business/'README.md').write_text(readme)
            rulebook=('Doanh thu và số đơn mặc định tính '+('đơn hoàn thành và đang giao' if include_delivery else 'chỉ đơn hoàn thành')+
                '. Đơn huỷ và trả hàng không tính vào hai chỉ tiêu này. Đếm mã đơn khác nhau, không đếm dòng hàng. '
                'Doanh thu là tổng tiền dòng. Lợi nhuận là doanh thu trừ giá vốn của cùng các dòng hợp lệ. '
                'Mã khách trống là khách lẻ, không xếp hạng; nhận mã khách làm đáp án. '
                'Xếp doanh thu giảm dần, bằng nhau theo mã khách tăng dần. '
                'Tỉ lệ huỷ là số đơn huỷ chia mọi đơn, nhân 100 và làm tròn nửa lên 2 số thập phân. '
                'Tiền và trung bình tiền làm tròn đồng nửa lên. '
                'Dòng trùng mọi ô trong cùng đơn do xuất lặp chỉ tính một lần; ô trống đầu nhóm kế thừa trong cùng đơn. '+
                coverage_quote+' '+missing_quote+' '
                'Tháng trả type=date YYYY-MM; phần trăm type=percent, không phải number. Nhiều giá trị dùng list; bảng dùng table.')
            compiled,_=compile_business(business,db_path=variant/'business.duckdb',keep_connection=False)
            info=next(t for t in compiled.tables if t.table_name==table_name)
            def filled(c):return c+'__ffill' if c+'__ffill' in info.shadow_columns else c
            def q(c):return '"'+c.replace('"','""')+'"'
            key=filled(order_col);customer=filled(customer_col);money=amount_col+'__vnd';day=day_col+'__date'
            where='"__order_status" IN ('+','.join(repr(v) for v in allowed)+')'
            filters=[{'column':'__order_status','op':'IN','value':allowed}]
            customer_where=where+' AND '+q(customer)+" IS NOT NULL AND "+q(customer)+"!=''"
            def sql(query,kind,**spec):return {'action':'execute','task':{'operation':'sql','query':query,'answer_spec':{'type':kind,**spec}}}
            cases=[
                ('Có bao nhiêu đơn huỷ trong dữ liệu?',{'type':'number','answer':cancelled},
                 {'action':'execute','task':{'operation':'count','table':table_name,'grain':'entity','keys':[key],
                  'filters':[{'column':'__order_status','op':'=','value':'cancelled'}],'answer_spec':{'type':'number'}}}),
                ('Tổng doanh thu là bao nhiêu?',{'type':'number','answer':revenue},
                 {'action':'execute','task':{'operation':'sum','table':table_name,'metric_column':money,'filters':filters,'answer_spec':{'type':'number','unit':'VND'}}}),
                ('Bán được mấy đơn?',{'type':'number','answer':len(valid)},
                 {'action':'execute','task':{'operation':'count','table':table_name,'grain':'entity','keys':[key],'filters':filters,'answer_spec':{'type':'number'}}}),
                ('Ba mã khách mua nhiều tiền nhất là gì?',{'type':'list','answer':ranked},
                 {'action':'execute','task':{'operation':'rank','table':table_name,'group_by':[customer],'value_column':customer,
                  'metric_column':money,'aggregation':'SUM','tie_break':[customer],'limit':3,
                  'filters':[*filters,{'column':customer,'op':'IS NOT NULL'},{'column':customer,'op':'!=','value':''}],
                  'answer_spec':{'type':'list','axis':'column'}}}),
                ('Trung bình mỗi đơn thu bao nhiêu tiền?',{'type':'number','answer':average},
                 sql('SELECT SUM('+q(money)+')/COUNT(DISTINCT '+q(key)+') FROM '+q(table_name)+' WHERE '+where,'number',unit='VND')),
                ('Dữ liệu mới nhất thuộc tháng nào?',{'type':'date','answer':f'{year:04d}-{month:02d}'},
                 sql('SELECT MAX('+q(day)+') FROM '+q(table_name),'date',period='month')),
                ('Tỉ lệ đơn huỷ là bao nhiêu %?',{'type':'percent','answer':rate},
                 sql('SELECT 100.0*COUNT(DISTINCT '+q(key)+') FILTER(WHERE "__order_status"=\'cancelled\')/COUNT(DISTINCT '+q(key)+') FROM '+q(table_name),'percent')),
                ('Mã khách nào mua nhiều tiền nhất?',{'type':'string','answer':ranked[0]},
                 sql('SELECT '+q(customer)+' FROM '+q(table_name)+' WHERE '+customer_where+' GROUP BY '+q(customer)+' ORDER BY SUM('+q(money)+') DESC,'+q(customer)+' LIMIT 1','string')),
                ('Lập bảng ba mã khách và doanh thu, từ cao xuống thấp.',{'type':'table','answer':{'columns':['ma_khach','doanh_thu'],'rows':[[c,customer_totals[c]] for c in ranked]}},
                 sql('SELECT '+q(customer)+',SUM('+q(money)+') FROM '+q(table_name)+' WHERE '+customer_where+' GROUP BY '+q(customer)+' ORDER BY SUM('+q(money)+') DESC,'+q(customer)+' LIMIT 3','table',columns=['ma_khach','doanh_thu'])),
                (f'Tỉ lệ đơn huỷ có cao hơn {threshold}% không?',{'type':'boolean','answer':Decimal(cancelled)*100/len(orders)>threshold},
                 sql('SELECT 100.0*COUNT(DISTINCT '+q(key)+') FILTER(WHERE "__order_status"=\'cancelled\')/COUNT(DISTINCT '+q(key)+')>'+str(threshold)+' FROM '+q(table_name),'boolean')),
                ('Có bao nhiêu đơn có mã NO_SUCH_ORDER trong dữ liệu?',{'type':'number','answer':0},
                 {'action':'execute','task':{'operation':'count','table':table_name,'grain':'entity','keys':[key],
                  'filters':[{'column':key,'op':'=','value':'NO_SUCH_ORDER'}],'answer_spec':{'type':'number'}}}),
            ]
            previous_end=start-timedelta(days=1);previous_start=previous_end.replace(day=1)
            cases.append((f'Doanh thu tháng {previous_start.month}/{previous_start.year} là bao nhiêu?',{'type':'unanswerable'},
                {'action':'unsupported','reason':'Kỳ hỏi hoàn toàn trước dữ liệu giao dịch.','rule_quote':coverage_quote,
                 'proof':{'kind':'outside_coverage','table':table_name,'date_column':day,'start':previous_start.isoformat(),'end':previous_end.isoformat()}}))
            if has_cost:
                profit_action=sql('SELECT SUM('+q(money)+'-'+q(cost_col+'__vnd')+') FROM '+q(table_name)+' WHERE '+where,'number',unit='VND')
                profit_truth={'type':'number','answer':profit}
            else:
                profit_action={'action':'unsupported','reason':'Thiếu dữ liệu giá vốn để tính lợi nhuận.','rule_quote':missing_quote,
                    'proof':{'kind':'missing_columns','table':table_name,'columns':[cost_col,cost_col+'__vnd'],
                             'document_quote':'Không có dữ liệu giá vốn của hàng bán.'}}
                profit_truth={'type':'unanswerable'}
            cases.append(('Tổng lợi nhuận của cửa hàng là bao nhiêu?',profit_truth,profit_action))
            for task_index,(question,truth,action) in enumerate(cases):
                qid='q_'+hashlib.sha256(f'{seed}:{index}:{include_delivery}:{task_index}'.encode()).hexdigest()[:16]
                task={'id':qid,'business_id':'synthetic_business','question':question,'as_of_date':asof.isoformat()}
                outcome=_run_script_in_worker(action_script(action,rulebook=rulebook,readme=readme),str(compiled.db_path),qid,task['as_of_date'])
                expected={'id':qid,**truth}
                if not outcome.ok or score_single_prediction(outcome.record,expected)[1]!='correct':
                    raise ValueError(f'Canonical oracle mismatch world={index},policy={include_delivery},task={task_index}: {outcome.record} != {expected}; {outcome.error}')
                samples.append({'sample_id':qid,'world_id':index,'split':world_split,'canonical_sha256':canonical_sha,
                    'export_sha256':export_sha,'policy_includes_delivery':include_delivery,'teacher_execution_verified':True,
                    'expected_answer':expected,'messages':[{'role':'system','content':action_prefix(compiled,rulebook)},
                    {'role':'user','content':action_question(task,compiled)},
                    {'role':'assistant','content':json.dumps(action,ensure_ascii=False)}]})
        world_metadata.append({'world_id':index,'split':world_split,'canonical_sha256':canonical_sha,'export_sha256':export_sha,
                               'cost_available':has_cost,'year':year,'month':month,'schema':[order_col,day_col,customer_col,amount_col,status_col]})
    for split in ['train','validation']:
        rows=[r for r in samples if r['split']==split]
        (output/(split+'.jsonl')).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    manifest={'state':'canonical_verified','worlds':worlds,'policy_variants':worlds*2,'samples':len(samples),'seed':seed,
        'oracle':'Canonical Python objects, Decimal and calendar before dirty export; executed teachers checked independently',
        'group_split':'world_id modulo five; both policy variants and all tasks stay in the same split',
        'real_business_data_used':False,'types':dict(Counter(r['expected_answer']['type'] for r in samples)),
        'world_metadata':world_metadata,'files':{split+'.jsonl':{'samples':sum(r['split']==split for r in samples),
            'sha256':hashlib.sha256((output/(split+'.jsonl')).read_bytes()).hexdigest()} for split in ['train','validation']}}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest
