"""Convert timestamped lists of scalar records into a linked event table."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def _event_column(values: list) -> pd.Series:
    """Infer a column without sending sparse integer keys through float64."""
    column = pd.Series(values, dtype=object)
    if pd.api.types.infer_dtype(column, skipna=True) == "integer" and column.hasnans:
        low, high = int(column.min()), int(column.max())
        if -(2**63) <= low and high < 2**63:
            return column.astype("Int64")
        if low >= 0 and high < 2**64:
            return column.astype("UInt64")
        return column  # Python integers outside the fixed-width ranges.
    return column.infer_objects()


def event_table(
    parents: pd.DataFrame,
    *,
    entity: str,
    records: str,
    event_id: str,
    timestamp: str,
    fields: Sequence[str],
    running_total_of: str | None = None,
) -> pd.DataFrame:
    """Expand timestamped event lists into a child table ready for relational joins.

    Supply one row per entity and a list of dictionaries in the records column.
    Each dictionary requires a globally unique event ID and a timestamp. Select
    scalar payload columns with fields. Empty lists yield zero child rows.

    Timestamps are normalized to naive UTC. Within each entity, events are
    ordered by timestamp then ID. Choose IDs reflecting source order when ties
    are meaningful. gap_days is missing for the first event. running_total_of
    optionally selects a complete numeric field to sum from zero per entity.
    The returned rows are sorted by event ID.
    """
    if isinstance(fields, str):
        raise ValueError("fields must be a sequence of column names")
    columns = [event_id, entity, timestamp, *fields, "gap_days"]
    if running_total_of is not None:
        if running_total_of not in fields or "running_total" in columns:
            raise ValueError(
                "Choose a payload field and reserve the output name running_total"
            )
    if len(set(columns)) != len(columns):
        raise ValueError("Choose distinct ID, timestamp and payload column names")
    if parents[entity].isna().any() or parents[entity].duplicated().any():
        raise ValueError("Each parent requires a unique, non-null key")
    rows = []
    for key, items in parents[[entity, records]].itertuples(index=False, name=None):
        if not isinstance(items, (list, tuple, np.ndarray)) or (
            isinstance(items, np.ndarray) and items.ndim != 1
        ):
            raise ValueError(f"{key!r}: expected a list of event records")
        for idx, item in enumerate(items):
            if (
                not isinstance(item, Mapping)
                or event_id not in item
                or timestamp not in item
            ):
                raise ValueError(
                    f"{key!r}, item {idx}: expected a record with an ID and timestamp"
                )
            payload = {
                field: item.get(field) for field in [event_id, timestamp, *fields]
            }
            if any(not pd.api.types.is_scalar(value) for value in payload.values()):
                raise ValueError(f"{key!r}, item {idx}: declared fields must be scalar")
            rows.append({**payload, entity: key})
    events = pd.DataFrame(
        {name: _event_column([row[name] for row in rows]) for name in columns[:-1]}
    )
    events[timestamp] = pd.to_datetime(
        events[timestamp], format="mixed", utc=True
    ).dt.tz_localize(None)
    if (
        events[[timestamp, event_id]].isna().any().any()
        or events[event_id].duplicated().any()
    ):
        raise ValueError(
            "Events require complete timestamps and globally unique, non-null IDs"
        )
    ordered = events.sort_values([entity, timestamp, event_id])
    ordered["gap_days"] = (
        ordered.groupby(entity)[timestamp].diff().dt.total_seconds() / 86400
    )
    if running_total_of is not None:
        amounts = pd.to_numeric(ordered[running_total_of], errors="raise")
        if amounts.isna().any():
            raise ValueError("A running total requires a value for every event")
        ordered["running_total"] = amounts.groupby(ordered[entity]).cumsum()
    return ordered.sort_values(event_id).reset_index(drop=True)
