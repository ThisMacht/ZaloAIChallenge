"""Zero-leakage Leave-One-Industry-Out (LOIO) and GroupKFold splits on train.

Train has 30 businesses structured as 5 industries x 6 businesses each.
Leave-One-Industry-Out (LOIO) directly simulates Private Test's unseen business types!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

def _training_groups() -> dict[str, tuple[str, ...]]:
    """Reproduce the five folds by position in the authorized local training split."""
    import os
    from pathlib import Path

    train = Path(os.environ.get("DATAMATE_TRAIN_DIR", "dataset/train"))
    folder = train / "data"
    if not folder.is_dir():
        return {}
    shops = sorted(p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(shops) != 30:
        raise ValueError("Expected all 30 training businesses")
    return {
        "tap_hoa": tuple(shops[:3] + shops[6:9]),
        "ca_phe": tuple(shops[3:6] + shops[9:12]),
        "vlxd": tuple(shops[12:18]),
        "nha_thuoc": tuple(shops[18:24]),
        "nha_hang": tuple(shops[24:]),
    }


TRAIN_INDUSTRY_GROUPS = _training_groups()

BUSINESS_TO_INDUSTRY: dict[str, str] = {
    biz: ind for ind, bizs in TRAIN_INDUSTRY_GROUPS.items() for biz in bizs
}


@dataclass(frozen=True)
class FoldSplit:
    fold_id: int
    held_out_industry: str
    train_businesses: tuple[str, ...]
    val_businesses: tuple[str, ...]


def get_loio_folds() -> list[FoldSplit]:
    """Return all 5 Leave-One-Industry-Out folds over the 30 training businesses."""
    if not TRAIN_INDUSTRY_GROUPS:
        raise FileNotFoundError("Set DATAMATE_TRAIN_DIR to the authorized training split")
    all_bizs = sorted(BUSINESS_TO_INDUSTRY)
    folds: list[FoldSplit] = []
    for idx, (ind, val_bizs) in enumerate(TRAIN_INDUSTRY_GROUPS.items()):
        val_set = set(val_bizs)
        tr_bizs = tuple(b for b in all_bizs if b not in val_set)
        folds.append(
            FoldSplit(
                fold_id=idx,
                held_out_industry=ind,
                train_businesses=tr_bizs,
                val_businesses=tuple(sorted(val_bizs)),
            )
        )
    return folds


def get_business_to_fold() -> dict[str, int]:
    """Map each of the 30 training business IDs to its 0..4 LOIO validation fold."""
    return {b: f.fold_id for f in get_loio_folds() for b in f.val_businesses}


@dataclass(frozen=True)
class ExperimentSplit:
    protocol: str
    development_businesses: tuple[str, ...]
    calibration_businesses: tuple[str, ...]
    holdout_businesses: tuple[str, ...]


def get_experiment_split() -> ExperimentSplit:
    """Reserve industry 4 for final evaluation and two shops per other industry
    for fresh, post-training calibration. Only development shops enter model
    selection, trajectory harvesting, SFT, or GRPO.
    """
    development: list[str] = []
    calibration: list[str] = []
    holdout: list[str] = []
    for fold in get_loio_folds():
        if fold.fold_id == 4:
            holdout.extend(fold.val_businesses)
        else:
            development.extend(fold.val_businesses[:-2])
            calibration.extend(fold.val_businesses[-2:])
    return ExperimentSplit(
        "development16_calibration8_industry_holdout6_v1",
        tuple(sorted(development)), tuple(sorted(calibration)), tuple(sorted(holdout)),
    )


def select_development_benchmark(
    questions: list[dict[str, Any]],
    gold_by_id: dict[str, Any],
    *,
    per_fold: int = 12,
) -> list[dict[str, Any]]:
    """Stratify development data only; never consult calibration/holdout labels."""
    allowed = set(get_experiment_split().development_businesses)
    biz_to_fold = get_business_to_fold()
    selected: list[dict[str, Any]] = []
    for fold_id in range(4):
        by_type: dict[str, list[dict[str, Any]]] = {}
        for question in sorted(questions, key=lambda q: q["id"]):
            business = question["business_id"]
            if business in allowed and biz_to_fold[business] == fold_id:
                by_type.setdefault(gold_by_id[question["id"]]["type"], []).append(question)
        picked: list[dict[str, Any]] = []
        row = 0
        while len(picked) < per_fold and any(row < len(items) for items in by_type.values()):
            for kind in sorted(by_type):
                if row < len(by_type[kind]) and len(picked) < per_fold:
                    picked.append(by_type[kind][row])
            row += 1
        selected.extend(picked)
    return selected
