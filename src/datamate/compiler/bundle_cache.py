"""Lossless Zstandard-Parquet export & instant DuckDB hydration for compiled DataMate splits.

Produces bit-for-bit identical DuckDB tables, views (`*_all`), `_calendar`, `_audit_stripped_rows`,
and `CompiledBusiness` metadata (`dossier_markdown`, `global_min_date`, `global_max_date`) in ~12 MB
for all 44 `train` + `public_test` businesses (~3.5M rows).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from datamate.compiler.duckdb_compiler import CompiledBusiness, CompiledTableInfo, compile_business


def export_split_to_parquet_pack(split_dir: str | Path, out_pack_dir: str | Path, *,
                                 business_ids: set[str] | None = None,
                                 include_answers: bool = True,
                                 semantic_views_enabled: bool = False) -> dict[str, int]:
    """Compile every business in `split_dir` and export its DuckDB tables/views as zstd Parquet."""
    sdir = Path(split_dir)
    odir = Path(out_pack_dir)
    odir.mkdir(parents=True, exist_ok=True)
    if business_ids is not None and (odir/'businesses').exists():
        stale={p.name for p in (odir/'businesses').iterdir() if p.is_dir()}-business_ids
        if stale:
            raise ValueError('Existing pack contains businesses outside the requested split')
    if not include_answers:
        (odir/'answers.jsonl').unlink(missing_ok=True)

    for meta_file in ("rulebook.md", "calendar.csv", "questions.jsonl", "answers.jsonl"):
        if meta_file=='answers.jsonl' and not include_answers:
            continue
        src = sdir / meta_file
        if src.exists():
            if business_ids is not None and meta_file=='questions.jsonl':
                records=[json.loads(line) for line in src.read_text().splitlines() if line.strip()]
                (odir/meta_file).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in records if row['business_id'] in business_ids))
            elif business_ids is not None and meta_file=='answers.jsonl':
                allowed={json.loads(line)['id'] for line in (odir/'questions.jsonl').read_text().splitlines() if line.strip()}
                (odir/meta_file).write_text(''.join(line+'\n' for line in src.read_text().splitlines() if line.strip() and json.loads(line)['id'] in allowed))
            else:
                (odir / meta_file).write_bytes(src.read_bytes())

    cal_path = sdir / "calendar.csv"
    data_root = sdir / "data"
    biz_dirs = sorted([p for p in data_root.iterdir() if p.is_dir()], key=lambda p: p.name)
    if business_ids is not None:
        if business_ids-{p.name for p in biz_dirs}:
            raise ValueError('Requested pack contains unknown businesses')
        biz_dirs=[p for p in biz_dirs if p.name in business_ids]

    total_tables = 0
    for bdir in biz_dirs:
        cb, con = compile_business(
            bdir,
            db_path=None,
            calendar_csv_path=cal_path if cal_path.exists() else None,
            keep_connection=True,
            semantic_views_enabled=semantic_views_enabled,
        )
        assert con is not None
        b_out = odir / "businesses" / bdir.name
        (b_out / "tables").mkdir(parents=True, exist_ok=True)

        # Export physical tables (including `_audit_stripped_rows`, excluding `_calendar` which is shared per split)
        view_sqls: dict[str, str] = {}
        rows_meta = con.execute(
            "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
        exported_tables: list[str] = []
        for tname, ttype in rows_meta:
            if tname == "_calendar":
                continue
            if ttype == "VIEW":
                vsql = con.execute(
                    "SELECT sql FROM duckdb_views() WHERE schema_name = 'main' AND view_name = ?",
                    [tname],
                ).fetchone()
                if vsql and vsql[0]:
                    view_sqls[tname] = vsql[0]
            else:
                pq_out = (b_out / "tables" / f"{tname}.parquet").resolve().as_posix()
                con.execute(f"COPY \"{tname}\" TO '{pq_out}' (FORMAT PARQUET, COMPRESSION ZSTD)")
                exported_tables.append(tname)
                total_tables += 1
        con.close()

        cb_dict = asdict(cb)
        cb_dict["business_dir"] = bdir.name
        cb_dict["db_path"] = None
        cb_dict["_exported_tables"] = sorted(exported_tables)
        cb_dict["_view_sqls"] = view_sqls
        (b_out / "compiled_meta.json").write_text(
            json.dumps(cb_dict, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    return {"businesses": len(biz_dirs), "tables": total_tables}


def hydrate_business_from_pack(
    split_pack_dir: str | Path,
    business_id: str,
    target_db_path: str | Path,
    *,
    semantic_views_enabled: bool = False,
) -> CompiledBusiness:
    """Reconstruct the exact `.duckdb` file and `CompiledBusiness` from a zstd Parquet pack."""
    pdir = Path(split_pack_dir)
    b_in = pdir / "businesses" / business_id
    meta = json.loads((b_in / "compiled_meta.json").read_text(encoding="utf-8"))
    if not semantic_views_enabled and any("semantic_view" in t.get("tags", []) for t in meta["tables"]):
        raise ValueError("Pack contains semantic views; rebuild with views off or explicitly opt in")

    db_file = Path(target_db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()

    con = duckdb.connect(str(db_file))
    try:
        cal_csv = pdir / "calendar.csv"
        if cal_csv.exists():
            c_posix = cal_csv.resolve().as_posix()
            con.execute(f"CREATE OR REPLACE TABLE _calendar AS SELECT * FROM read_csv_auto('{c_posix}', header=true)")

        for tname in meta.get("_exported_tables", []):
            pq_file = (b_in / "tables" / f"{tname}.parquet").resolve().as_posix()
            con.execute(f'CREATE OR REPLACE TABLE "{tname}" AS SELECT * FROM read_parquet(\'{pq_file}\')')

        for vname, vsql in meta.get("_view_sqls", {}).items():
            con.execute(vsql)
    finally:
        con.close()

    tables_info = [CompiledTableInfo(**t) for t in meta["tables"]]
    return CompiledBusiness(
        business_id=meta["business_id"],
        business_dir=b_in,
        db_path=db_file,
        readme_text=meta["readme_text"],
        tables=tables_info,
        stripped_audit_count=meta["stripped_audit_count"],
        global_min_date=meta["global_min_date"],
        global_max_date=meta["global_max_date"],
        compile_seconds=meta["compile_seconds"],
        dossier_markdown=meta["dossier_markdown"],
    )
