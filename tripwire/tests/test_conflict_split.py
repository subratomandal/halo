"""The train_c70 selection keeps every conflict row and spreads feasible rows evenly over families.

Runs without Halo: ``python3 -m tripwire.tests.test_conflict_split`` or pytest (needs huggingface_hub)."""

from collections import Counter

from tripwire.conflict_split import CONFLICT_SHARE, select_rows


def _rows(families: int = 40, per_kind: int = 8) -> tuple[list[str], list[str]]:
    kinds, fams = [], []
    for f in range(families):
        for _ in range(per_kind):
            kinds += ["conflict", "feasible"]
            fams += [f"fam{f}", f"fam{f}"]
    return kinds, fams


def test_every_conflict_row_kept_and_share_is_seventy_percent():
    kinds, fams = _rows()
    picked = select_rows(kinds, fams)
    counts = Counter(kinds[i] for i in picked)
    assert counts["conflict"] == 320
    assert abs(counts["conflict"] / len(picked) - CONFLICT_SHARE) < 0.005
    assert len(set(picked)) == len(picked)


def test_feasible_rows_spread_over_every_family():
    kinds, fams = _rows()
    per_family = Counter(fams[i] for i in select_rows(kinds, fams) if kinds[i] == "feasible")
    assert len(per_family) == 40
    assert max(per_family.values()) - min(per_family.values()) <= 1


def test_selection_is_deterministic():
    kinds, fams = _rows()
    assert select_rows(kinds, fams) == select_rows(kinds, fams)


if __name__ == "__main__":
    test_every_conflict_row_kept_and_share_is_seventy_percent()
    test_feasible_rows_spread_over_every_family()
    test_selection_is_deterministic()
    print("ok")  # noqa: T201 — CLI output
