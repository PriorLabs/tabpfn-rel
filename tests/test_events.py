import numpy as np
import pandas as pd
import pytest

from tabpfn_rel import event_table


def expand(groups: list, *, running_total_of: str | None = None) -> pd.DataFrame:
    parents = pd.DataFrame({"batch": range(len(groups)), "moves": groups})
    return event_table(
        parents,
        entity="batch",
        records="moves",
        event_id="id",
        timestamp="at",
        fields=["units"],
        running_total_of=running_total_of,
    )


def move(key: int, day: int, units: int | None) -> dict:
    return {"id": key, "at": f"2025-01-{day:02}", "units": units}


def test_order_exposes_intermediate_balance_and_future_event_preserves_prefix() -> None:
    receipts_first = [move(2, 2, -5), move(1, 1, 5)]
    shipments_first = [move(4, 2, 5), move(3, 1, -5)]
    original = expand([receipts_first, shipments_first], running_total_of="units")
    assert original.running_total.tolist() == [5, 0, -5, 0]
    assert original.gap_days.dropna().tolist() == [1, 1]
    later = expand(
        [receipts_first + [move(5, 3, 4)], shipments_first], running_total_of="units"
    )
    pd.testing.assert_frame_equal(original, later[later.id != 5])


def test_array_records_ties_empty_lists_and_optional_total() -> None:
    result = expand([[], np.array([move(2, 1, -1), move(1, 1, 1)], dtype=object)])
    assert result.id.tolist() == [1, 2]
    assert result.batch.tolist() == [1, 1]
    assert pd.isna(result.gap_days.iloc[0]) and result.gap_days.iloc[1] == 0
    assert "running_total" not in result
    assert expand([[]], running_total_of="units").empty


@pytest.mark.parametrize(
    "groups",
    [
        [[move(1, 1, 1)], [move(1, 2, 2)]],
        [[move(1, 1, None)]],
        [[{"id": 1, "units": 2}]],
    ],
)
def test_unusable_events_raise(groups: list) -> None:
    with pytest.raises(ValueError):
        expand(groups, running_total_of="units")
