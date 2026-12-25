"""Observed key cardinality and typed date ranges; no question labels or defaults."""

from __future__ import annotations

import json
import unicodedata
import duckdb


def _quote(name):return '"'+name.replace('"','""')+'"'


def build_profile_context(compiled, *, max_tables=24, max_keys=8) -> str:
    profiles=[]
    tables=[t for t in compiled.tables if not t.unioned_into]
    with duckdb.connect(str(compiled.db_path),read_only=True) as con:
        for table in tables[:max_tables]:
            candidates=[]
            for name in table.raw_columns:
                normalized=''.join(c for c in unicodedata.normalize('NFD',name.lower().replace('đ','d')) if unicodedata.category(c)!='Mn')
                if normalized.startswith(('ma ','ma_','id_','so phieu','so don')) or normalized=='id' or normalized.endswith('_id'):
                    candidates.append(name+'__ffill' if name+'__ffill' in table.shadow_columns else name)
            counts=[]
            for name in candidates[:max_keys]:
                col=_quote(name)
                nonempty,distinct=con.execute('SELECT COUNT(NULLIF(TRIM(CAST('+col+' AS VARCHAR)),\'\')),'+
                    'COUNT(DISTINCT NULLIF(TRIM(CAST('+col+' AS VARCHAR)),\'\')) FROM '+_quote(table.table_name)).fetchone()
                counts.append({'column':name,'nonempty_rows':nonempty,'distinct_values':distinct})
            ranges=[]
            for name,kind in table.shadow_columns.items():
                if name.endswith('__date'):
                    low,high=con.execute('SELECT MIN('+_quote(name)+'),MAX('+_quote(name)+') FROM '+_quote(table.table_name)).fetchone()
                    ranges.append({'column':name,'min':str(low) if low is not None else None,'max':str(high) if high is not None else None})
            profiles.append({'table':table.table_name,'rows':table.row_count,'candidate_identifiers':counts,'date_ranges':ranges})
    return ('## Observed data profiles (candidate identifiers are not automatically proven entity keys)\n'+
            json.dumps({'tables':profiles,'unprofiled_tables':max(0,len(tables)-max_tables)},ensure_ascii=False))
