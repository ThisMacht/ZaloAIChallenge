"""SQL-native specialist adapter with exact typed results and retained raw SQL."""

from __future__ import annotations

import re

from datamate.agent.single_path import SinglePathOrchestrator


def sql_record_script(raw: str) -> str | None:
    answer=re.findall(r'<answer>(.*?)</answer>',raw,flags=re.DOTALL|re.IGNORECASE)
    if not answer:
        return None
    blocks=re.findall(r'```sql\s*(.*?)```',answer[-1],flags=re.DOTALL|re.IGNORECASE)
    query=blocks[-1].strip() if blocks else answer[-1].strip()
    return ("import json\n_query="+repr(query)+"\n"
            "_statements=con.extract_statements(_query)\n"
            "if len(_statements)!=1 or str(_statements[0].type).split('.')[-1]!='SELECT':\n"
            "    raise ValueError('Return exactly one SELECT query')\n"
            "_rows=con.execute(_query).fetchall()\n"
            "if len(_rows)!=1 or len(_rows[0])!=1:\n"
            "    raise ValueError('Return one row and one column containing a typed JSON answer')\n"
            "RESULT=json.loads(_rows[0][0]) if isinstance(_rows[0][0],str) else _rows[0][0]\n")


class NativeSQLOrchestrator(SinglePathOrchestrator):
    def extract_code(self,raw_output):return sql_record_script(raw_output)

    def repair_prompt(self,failed_code,error):
        return ('The executed SQL failed. Preserve question meaning and missing information; '+
                'return a corrected SQL query inside <answer>```sql ... ```</answer>. '+
                'The result must be one JSON object with type and answer (or unanswerable/reason).\n'+error[-2500:])

    def build_prefix(self,compiled_biz,rulebook_text):
        return '''You translate Vietnamese business questions into DuckDB SQL.
Use the active rulebook, question overrides, as-of date and actual database values.
Reason in <think>...</think>, then return the final query in
<answer>```sql ... ```</answer>. The query must return exactly ONE row and ONE column:
a JSON object with type and answer, or type=unanswerable and reason. Supported types:
number, percent, string, date, boolean, list, table, unanswerable, abstain.
Use DuckDB json_object and list aggregation to build that typed answer in SQL.
Example shape only: SELECT json_object('type','number','answer',SUM(actual_money_column)) FROM actual_table.
Choose the type from the question. A month is date YYYY-MM; a ranking list is an ordered
JSON list; money is integer VND. Counts of orders require distinct logical order keys
when the source has product lines. Exclude walk-in customers before named-customer rankings
according to active rules. Missing cost or wholly unsupported periods are not numeric zero.
Each metric can need different status filters; preserve explicit question overrides.
Do not invent unavailable columns or infer missing business information without a rule.
'''+'\n## ACTIVE RULEBOOK\n'+rulebook_text+'\n## BUSINESS DOSSIER\n'+compiled_biz.dossier_markdown
