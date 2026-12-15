"""Unit tests for the rolling time-window feature addition (`tabpfn_rel/windows`).

A three-station toy database: `obs` is the event table (one reading per station per
day), `links` connects a station to its neighbours. Expected values are worked out
by hand from the readings, so each test states exactly which rows a window may read.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from relbench.base import Database, Table

from tabpfn_rel.features import FeaturePipeline
from tabpfn_rel.windows import (
    LinkedPath,
    OwnPath,
    WindowConfig,
    WindowFeaturizer,
    find_paths,
)

DAY = pd.Timestamp("2024-01-01")


def _db() -> Database:
    stations = pd.DataFrame({"sid": [0, 1, 2], "elev": [100.0, 200.0, 300.0]})
    days = pd.date_range(DAY, periods=10, freq="D")
    # Station s on day i reads depth = 10*s + i, so every value names its row.
    obs = pd.DataFrame(
        [(s, d, float(10 * s + i)) for s in range(3) for i, d in enumerate(days)],
        columns=["sid", "date", "depth"],
    )
    links = pd.DataFrame({"sid": [0, 0, 1], "nb": [1, 2, 0], "km": [5.0, 9.0, 5.0]})
    return Database(
        {
            "stations": Table(stations, {}, "sid", None),
            "obs": Table(obs, {"sid": "stations"}, None, "date"),
            "links": Table(links, {"sid": "stations", "nb": "stations"}, None, None),
        }
    )


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        entity_table="stations", entity_col="sid", time_col="t", target_col="y"
    )


def _table(rows: list[tuple[int, str]]) -> Table:
    df = pd.DataFrame(rows, columns=["sid", "t"])
    df["t"] = pd.to_datetime(df["t"])
    df["y"] = 0
    return Table(df, {"sid": "stations"}, None, "t")


def _run(config: dict, rows: list[tuple[int, str]]) -> pd.DataFrame:
    cfg = WindowConfig.from_config(config)
    assert cfg is not None
    table = _table(rows)
    base = pd.DataFrame({"f0": np.zeros(len(rows))})
    return WindowFeaturizer(cfg).fit(base, _db(), _task(), table)


# -- configuration -----------------------------------------------------------


def test__no_window_days__feature_is_off() -> None:
    assert WindowConfig.from_config({}) is None
    assert WindowConfig.from_config({"window_days": []}) is None
    pipe = FeaturePipeline({})
    assert pipe.windows is None
    assert not pipe.enabled


def test__window_days__enables_the_pipeline_step() -> None:
    pipe = FeaturePipeline({"window_days": [30, 7]})
    assert pipe.enabled
    assert pipe.windows is not None
    assert pipe.windows.cfg.days == (7, 30)


def test__unknown_aggregate__raises() -> None:
    with pytest.raises(ValueError, match="window_aggs"):
        WindowConfig.from_config({"window_days": [7], "window_aggs": ["median"]})


# -- paths -------------------------------------------------------------------


def test__find_paths__own_events_and_neighbours_one_way() -> None:
    own, linked = find_paths(_db(), "stations")
    assert own == [OwnPath("obs", "sid")]
    # `links.sid` is declared first, so it is the entity's side: only
    # "my neighbours' readings", not also "stations that list me".
    assert linked == [LinkedPath("links", "sid", "nb", "stations", "obs", "sid")]


# -- values and leakage ------------------------------------------------------


def test__own_windows__read_only_rows_before_the_cutoff() -> None:
    # Cutoff 2024-01-06 00:00: station 0 has readings on days 0..4 (depth 0..4).
    # The reading dated exactly at the cutoff (depth 5) must not be read.
    out = _run({"window_days": [2, 30], "window_last_k": 2}, [(0, "2024-01-06")])
    row = out.iloc[0]
    assert row["win[obs].count_30d"] == 5
    assert row["win[obs].depth_max_30d"] == 4
    assert row["win[obs].depth_sum_30d"] == 0 + 1 + 2 + 3 + 4
    # A 2-day window reaches back to 2024-01-04: days 3 and 4.
    assert row["win[obs].count_2d"] == 2
    assert row["win[obs].depth_mean_2d"] == pytest.approx(3.5)
    assert row["win[obs].depth_last1"] == 4
    assert row["win[obs].depth_last2"] == 3
    assert row["win[obs].last_age_days"] == pytest.approx(1.0)


def test__linked_windows__combine_neighbours_readings() -> None:
    # Station 0's neighbours are 1 and 2. Before 2024-01-04 each has days 0..2:
    # station 1 reads 10, 11, 12 and station 2 reads 20, 21, 22.
    out = _run({"window_days": [30], "window_last_k": 1}, [(0, "2024-01-04")])
    row = out.iloc[0]
    p = "win[links.nb>obs]."
    assert row[p + "depth_last1_mean_linked"] == pytest.approx((12 + 22) / 2)
    assert row[p + "depth_last1_max_linked"] == 22
    assert row[p + "depth_max_30d_max_linked"] == 22
    assert row[p + "depth_sum_30d_mean_linked"] == pytest.approx((33 + 63) / 2)
    assert row[p + "n_linked"] == 2
    assert row[p + "n_linked_active_30d"] == 2


def test__entity_without_links__gets_missing_linked_features() -> None:
    out = _run({"window_days": [7]}, [(2, "2024-01-05"), (0, "2024-01-05")])
    p = "win[links.nb>obs]."
    assert np.isnan(out.loc[0, p + "depth_max_7d_max_linked"])
    assert np.isnan(out.loc[0, p + "n_linked"])
    assert out.loc[1, p + "n_linked"] == 2
    # Own readings are still there for the unlinked station.
    assert out.loc[0, "win[obs].depth_max_7d"] == 23


def test__no_row_reads_the_future() -> None:
    # For every anchor, the newest value any own feature reports must predate it.
    rows = [(s, f"2024-01-{d:02d}") for s in range(3) for d in range(1, 12)]
    out = _run({"window_days": [3, 30], "window_last_k": 1}, rows)
    for (s, t), last in zip(rows, out["win[obs].depth_last1"]):
        cutoff_index = (pd.Timestamp(t) - DAY).days
        if cutoff_index <= 0:
            assert np.isnan(last)
        else:
            assert last == 10 * s + min(cutoff_index, 10) - 1


def test__rows_keep_the_label_table_order() -> None:
    rows = [(2, "2024-01-05"), (0, "2024-01-09"), (1, "2024-01-03")]
    out = _run({"window_days": [30], "window_last_k": 1}, rows)
    assert list(out["win[obs].depth_last1"]) == [23.0, 7.0, 11.0]


def test__transform__keeps_the_fit_schema() -> None:
    cfg = WindowConfig.from_config({"window_days": [7]})
    feat = WindowFeaturizer(cfg)
    db, task = _db(), _task()
    train = feat.fit(pd.DataFrame({"f0": [0.0]}), db, task, _table([(0, "2024-01-05")]))
    # A test anchor before any reading still gets every column, as missing values.
    test = feat.transform(
        pd.DataFrame({"f0": [0.0]}), db, task, _table([(1, "2023-06-01")])
    )
    assert list(test.columns) == list(train.columns)
    assert np.isnan(test.loc[0, "win[obs].depth_max_7d"])


# -- schema edge cases -------------------------------------------------------


def test__two_keys_to_the_entity__get_distinct_column_names() -> None:
    # `trades` points at `stations` twice (buyer and seller): each key gets its
    # own path, and the shared short label is replaced by the full one.
    db = _db()
    trades = pd.DataFrame(
        {
            "buyer": [0, 0, 1],
            "seller": [1, 2, 0],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02"]),
            "qty": [1.0, 2.0, 4.0],
        }
    )
    db.table_dict["trades"] = Table(
        trades, {"buyer": "stations", "seller": "stations"}, None, "date"
    )
    cfg = WindowConfig.from_config({"window_days": [30], "window_last_k": 1})
    out = WindowFeaturizer(cfg).fit(
        pd.DataFrame({"f0": [0.0]}), db, _task(), _table([(0, "2024-01-05")])
    )
    row = out.iloc[0]
    assert row["win[trades.buyer].qty_sum_30d"] == 1.0 + 2.0
    assert row["win[trades.seller].qty_sum_30d"] == 4.0
    # Unambiguous paths keep their short names.
    assert "win[obs].depth_max_30d" in out.columns


def test__duplicate_link_rows__count_each_neighbour_once() -> None:
    db = _db()
    links = db.table_dict["links"].df
    db.table_dict["links"].df = pd.concat([links, links.iloc[[0]]], ignore_index=True)
    cfg = WindowConfig.from_config({"window_days": [30], "window_last_k": 1})
    out = WindowFeaturizer(cfg).fit(
        pd.DataFrame({"f0": [0.0]}), db, _task(), _table([(0, "2024-01-04")])
    )
    row = out.iloc[0]
    p = "win[links.nb>obs]."
    assert row[p + "n_linked"] == 2
    assert row[p + "count_30d_max_linked"] == 3
    assert row[p + "depth_sum_30d_mean_linked"] == pytest.approx((33 + 63) / 2)


def test__inactive_neighbour__counts_as_zero_rows() -> None:
    # Station 2 stops reporting after day 1, so before 2024-01-10 it has no
    # reading in a 3-day window while station 1 has three.
    db = _db()
    obs = db.table_dict["obs"].df
    db.table_dict["obs"].df = obs[
        (obs.sid != 2) | (obs.date < DAY + pd.Timedelta(2, "D"))
    ]
    cfg = WindowConfig.from_config({"window_days": [3]})
    out = WindowFeaturizer(cfg).fit(
        pd.DataFrame({"f0": [0.0, 0.0]}),
        db,
        _task(),
        _table([(0, "2024-01-10"), (1, "2024-01-30")]),
    )
    p = "win[links.nb>obs]."
    assert out.loc[0, p + "n_linked"] == 2
    assert out.loc[0, p + "n_linked_active_3d"] == 1
    assert out.loc[0, p + "count_3d_mean_linked"] == pytest.approx(3 / 2)
    # Station 1's only neighbour (0) has nothing in the window: zero, not missing.
    assert out.loc[1, p + "n_linked_active_3d"] == 0
    assert out.loc[1, p + "count_3d_mean_linked"] == 0


def test__last_k__breaks_timestamp_ties_by_table_order() -> None:
    db = _db()
    obs = db.table_dict["obs"].df
    extra = pd.DataFrame(
        {"sid": [0], "date": [DAY + pd.Timedelta(3, "D")], "depth": [99.0]}
    )
    db.table_dict["obs"].df = pd.concat([obs, extra], ignore_index=True)
    cfg = WindowConfig.from_config({"window_days": [30], "window_last_k": 2})
    for _ in range(3):
        out = WindowFeaturizer(cfg).fit(
            pd.DataFrame({"f0": [0.0]}), db, _task(), _table([(0, "2024-01-05")])
        )
        # Day 3 has depth 3 and, later in the table, 99: the later row is newest.
        assert out.loc[0, "win[obs].depth_last1"] == 99
        assert out.loc[0, "win[obs].depth_last2"] == 3
