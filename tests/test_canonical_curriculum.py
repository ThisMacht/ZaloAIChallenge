import json
from datamate.synth.contract_curriculum import build_curriculum


def test_canonical_oracle_survives_continuations_and_duplicate_export_rows(tmp_path):
    output=tmp_path/'worlds'
    report=build_curriculum(output,worlds=2,seed=91)
    assert report['samples']==28
    rows=[json.loads(line) for line in (output/'canonical_verified.jsonl').read_text().splitlines()]
    assert all(row['teacher_execution_verified'] for row in rows)
    for index in range(2):
        pair=[x for x in report['counterfactual_pairs'] if x['world_id']==index]
        assert pair[1]['revenue']>pair[0]['revenue']
        assert pair[1]['orders']>pair[0]['orders']
