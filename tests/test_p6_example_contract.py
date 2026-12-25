import hashlib
import json

import pytest

from scripts.check_p6_example_contract import check_bank, probe_example


def example(*,correct):
    join='AND l."Đơn vị tính"=c."Đơn vị quy đổi"' if correct else ''
    return dict(example_id='fixture',source_question_id='q_fixture_source',source_business_id='synthetic',
        question='Mặt hàng nào bán chạy nhất trong tuần vừa rồi?',as_of_date='2026-01-10',category='ranking',
        source_schema={'don_hang_chi_tiet':[['fixture','VARCHAR']],'danh_sach_quy_doi':[['fixture','VARCHAR']]},
        code='''rows=con.execute(\'\'\'SELECT l."Tên sản phẩm",SUM(l."Số lượng sản phẩm__qty"*COALESCE(c."Tỉ lệ quy đổi__qty",1)) AS qty
FROM don_hang_chi_tiet l LEFT JOIN danh_sach_quy_doi c ON l."Tên sản phẩm"=c."Tên sản phẩm" '''+join+'''
GROUP BY 1 ORDER BY qty DESC,1 LIMIT 1\'\'\').fetchone()
RESULT={'type':'string','answer':rows[0]}''')


def test_world_oracle_exposes_wrong_units_and_fanout_with_positive_controls():
    wrong=probe_example(example(correct=False))
    assert [x['passes'] for x in wrong]==[False,True,False,True]
    corrected=probe_example(example(correct=True))
    assert all(x['passes'] for x in corrected)
    assert [x['world_totals'] for x in wrong]==[x['world_totals'] for x in corrected]


def test_contract_scope_and_checksum_do_not_silently_qualify_unsupported_bank(tmp_path):
    path=tmp_path/'bank.json'
    data=dict(schema='p6_bounded_examples_v1',rulebook_sha256='a'*64,provenance={},examples=[])
    path.write_text(json.dumps(data));digest=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='checksum'):check_bank(path,'b'*64)
    with pytest.raises(ValueError,match='No supported'):check_bank(path,digest)
