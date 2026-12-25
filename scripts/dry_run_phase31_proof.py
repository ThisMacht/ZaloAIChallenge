"""CPU-only, label-free recheck of Phase-3.1 promotion on saved GPU evidence.

Reads only Guarded traces and the corresponding compiled DuckDB files from the
specified archive; writes no submission and does not call a model. Intended for
controlled diagnosis, not an unbiased accuracy estimate.

Usage: uv run python scripts/dry_run_phase31_proof.py \
    --archive molab_upload/datamate_phase3_final_results.tar.gz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory

from datamate.agent.semantic_promotion import verify_order_count_promotion

TRACE_PREFIX = 'outputs/gpu_flagged4_guarded/traces/'
DB_PREFIX = 'outputs/gpu_flagged4_guarded/databases/'


def inspect_archive(archive: Path) -> dict:
    rows = []
    with tarfile.open(archive, 'r:gz') as tar, TemporaryDirectory(prefix='phase31_') as tmp:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        trace_names = sorted(name for name in members
                             if name.startswith(TRACE_PREFIX) and name.endswith('.json'))
        if not trace_names:
            raise ValueError('No saved Phase-3 Guarded traces in this archive')
        for name in trace_names:
            member = members[name]
            if member.size > 1024 * 1024:
                raise ValueError('Unreasonably large trace: ' + name)
            trace = json.loads(tar.extractfile(member).read())
            biz = trace.get('business_id')
            if not isinstance(biz, str) or not re.fullmatch(r'biz_\d+', biz):
                raise ValueError('Unsafe business ID')
            dbname = DB_PREFIX + biz + '.duckdb'
            dbmember = members.get(dbname)
            if dbmember is None or dbmember.size > 128 * 1024 * 1024:
                raise ValueError('Compiled DuckDB database missing or too large: ' + dbname)
            dbfile = Path(tmp) / (biz + '.duckdb')
            if not dbfile.exists():
                dbfile.write_bytes(tar.extractfile(dbmember).read())
            contract = trace.get('task_contract') or {}
            original_audit = contract.get('semantic_audit_v1') or {}
            repair = contract.get('semantic_repair_v1') or {}
            if not repair.get('attempted'):
                rows.append({'id':trace['question_id'],'attempted':False,'promote':False})
                continue
            result = verify_order_count_promotion(
                original_code=trace['sql_code'], original_record=trace['sql_record'],
                repaired_code=repair.get('candidate_code'),
                repaired_record=repair.get('candidate_record'),
                original_audit=original_audit,
                repaired_audit=repair.get('candidate_audit_v1') or {},
                db_path=dbfile, question=trace.get('question'),
            )
            rows.append({'id':trace['question_id'], 'business':biz, 'attempted':True, **result})
    return {'questions':len(rows), 'promotions':sum(x.get('promote',False) for x in rows),
            'results':rows, 'interpretation':'Label-free retrospective diagnostic, not an accuracy estimate'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_archive(args.archive),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
