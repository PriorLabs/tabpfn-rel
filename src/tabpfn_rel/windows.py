"""Rolling time windows: what happened in the last N days, in linked tables.

DFS (`relarena_core.featurization.build_dfs_features`) summarises each linked event
table over *all* history before an anchor's cutoff (max, min, mean, std, count,
mode). It has no notion of "the last 7 days" and no ordered "last k readings", so a
model sees an entity's 20-year average instead of last week. And when entities are
linked to each other (a station to its nearby stations, a user to their friends),
DFS does not walk back into the entity table, so the linked entities' events are
not reached at all.

`WindowFeaturizer` adds both, for two link shapes found from the schema:

  * **own** — an event table with a time column and a foreign key to the entity
    table (`entity <- events`). Per anchor: `mean`/`max`/`sum` of each numeric
    column over each window, a row count per window, the `last_k` most recent
    values, and the age in days of the most recent row.
  * **linked** — a link table with one foreign key to the entity table and another
    to a table that has its own event tables (`entity <- link -> other <- events`;
    `other` may be the entity table itself; then the first-declared key is read as
    the entity's side, so only "my linked entities' events" is built). The own-shape
    summaries are computed
    for every distinct linked entity (one with no events in the window counts as
    zero rows), then combined across them with `mean` and `max`, plus how many
    linked entities had any events in the window.

Every summary reads only event rows dated strictly before the anchor's cutoff (and
link rows dated before it, when the link table has a time column), matching
fastdfs' strict cutoff join. The lookback is the longest window; `last_k` values
come from inside it. Stateless apart from the column list fixed at `fit`, so
train and val/test frames share one schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from relbench.base import Database, EntityTask, Table

_ROW = "__win_row__"
_CUT = "__win_cutoff__"
_ENT = "__win_entity__"
_ORD = "__win_ord__"
_AGGS = ("mean", "max", "sum")


@dataclass(frozen=True)
class OwnPath:
    """`entity <- events`: `events.fkey` points at the entity table."""

    events: str
    fkey: str

    @property
    def label(self) -> str:
        """The short column-name prefix for this path."""
        return f"{self.events}"

    @property
    def full_label(self) -> str:
        """A prefix that names every key, used when short prefixes collide."""
        return f"{self.events}.{self.fkey}"


@dataclass(frozen=True)
class LinkedPath:
    """`entity <- link -> other <- events`.

    `link.src` points at the entity table, `link.dst` at `other`, and
    `events.fkey` at `other`.
    """

    link: str
    src: str
    dst: str
    other: str
    events: str
    fkey: str

    @property
    def label(self) -> str:
        """The short column-name prefix for this path."""
        return f"{self.link}.{self.dst}>{self.events}"

    @property
    def full_label(self) -> str:
        """A prefix that names every key, used when short prefixes collide."""
        return f"{self.link}.{self.src}>{self.dst}>{self.events}.{self.fkey}"


def path_labels(paths: list[OwnPath | LinkedPath]) -> list[str]:
    """Column prefixes for `paths`: the short label, or the full one when shared.

    Two paths share a short label when, for example, an event table has two foreign
    keys to the entity table (a buyer and a seller), so those paths name every key.
    """
    short = [p.label for p in paths]
    return [p.full_label if short.count(p.label) > 1 else p.label for p in paths]


@dataclass
class WindowConfig:
    """The knobs read from a model config (see `WindowConfig.from_config`)."""

    days: tuple[int, ...] = (7, 30)
    last_k: int = 3
    aggs: tuple[str, ...] = _AGGS
    linked: bool = True
    columns: dict[str, list[str]] | None = None  # per event table; None = all numeric

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> WindowConfig | None:
        """`None` unless `window_days` is set to a non-empty list of day counts."""
        days = config.get("window_days")
        if not days:
            return None
        days = tuple(sorted({int(d) for d in days}))
        if days[0] <= 0:
            raise ValueError(f"window_days must be positive; got {days}")
        aggs = tuple(config.get("window_aggs", _AGGS))
        bad = set(aggs) - set(_AGGS)
        if bad:
            raise ValueError(f"window_aggs supports {_AGGS}; got {sorted(bad)}")
        return cls(
            days=days,
            last_k=int(config.get("window_last_k", 3)),
            aggs=aggs,
            linked=bool(config.get("window_linked", True)),
            columns=config.get("window_columns"),
        )


def find_paths(
    db: Database, entity_table: str
) -> tuple[list[OwnPath], list[LinkedPath]]:
    """The own and linked paths the schema offers, in a deterministic order."""
    tables = db.table_dict

    def event_children(parent: str) -> list[tuple[str, str]]:
        return sorted(
            (name, col)
            for name, t in tables.items()
            if t.time_col is not None
            for col, p in t.fkey_col_to_pkey_table.items()
            if p == parent
        )

    own = [OwnPath(e, f) for e, f in event_children(entity_table)]
    linked: list[LinkedPath] = []
    for name, t in sorted(tables.items()):
        # Schema order, not sorted: when both keys point at the entity table (a
        # station and its neighbour), the first-declared key is the entity's side,
        # so the path reads "my neighbours' events" and not also the reverse.
        fks = list(t.fkey_col_to_pkey_table.items())
        for i, (src, src_parent) in enumerate(fks):
            if src_parent != entity_table:
                continue
            for j, (dst, other) in enumerate(fks):
                if dst == src or (other == entity_table and j < i):
                    continue
                for events, fkey in event_children(other):
                    if events == name:
                        continue
                    linked.append(LinkedPath(name, src, dst, other, events, fkey))
    return own, linked


def _numeric_columns(t: Table, keep: list[str] | None) -> list[str]:
    skip = {t.time_col, t.pkey_col, *t.fkey_col_to_pkey_table}
    cols = [
        c
        for c in t.df.columns
        if c not in skip
        and pd.api.types.is_numeric_dtype(t.df[c])
        and not pd.api.types.is_bool_dtype(t.df[c])
    ]
    if keep is not None:
        cols = [c for c in cols if c in keep]
    return cols


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _summary_sql(
    cfg: WindowConfig, cols: list[str], t_col: str, prefix: str
) -> list[str]:
    """SELECT expressions summarising event rows `e` before each anchor's cutoff."""
    out = []
    t = f"e.{_q(t_col)}"
    for d in cfg.days:
        in_win = f"{t} >= a.{_CUT} - INTERVAL {d} DAY"
        out.append(f"count(*) FILTER (WHERE {in_win}) AS {_q(f'{prefix}count_{d}d')}")
        for c in cols:
            for agg in cfg.aggs:
                fn = "avg" if agg == "mean" else agg
                out.append(
                    f"{fn}(e.{_q(c)}) FILTER (WHERE {in_win}) "
                    f"AS {_q(f'{prefix}{c}_{agg}_{d}d')}"
                )
    out.append(
        f"date_diff('second', max({t}), a.{_CUT}) / 86400.0 "
        f"AS {_q(f'{prefix}last_age_days')}"
    )
    for c in cols:
        for k in range(1, cfg.last_k + 1):
            out.append(
                f"max(e.{_q(c)}) FILTER (WHERE e.__rk = {k}) "
                f"AS {_q(f'{prefix}{c}_last{k}')}"
            )
    return out


@dataclass
class WindowFeaturizer:
    """Appends recency-window features for the own and linked paths (module doc)."""

    cfg: WindowConfig
    _columns: list[str] | None = field(default=None, init=False)

    def fit(
        self, df: pd.DataFrame, db: Database, task: EntityTask, table: Table
    ) -> pd.DataFrame:
        """Compute train features and fix the column schema."""
        feats = self._compute(db, task, table)
        self._columns = list(feats.columns)
        return _attach(df, feats)

    def transform(
        self, df: pd.DataFrame, db: Database, task: EntityTask, table: Table
    ) -> pd.DataFrame:
        """Compute val/test features with the schema fixed at `fit`."""
        if self._columns is None:
            raise RuntimeError("WindowFeaturizer.transform called before fit")
        feats = self._compute(db, task, table).reindex(columns=self._columns)
        return _attach(df, feats)

    def _compute(self, db: Database, task: EntityTask, table: Table) -> pd.DataFrame:
        if task.time_col is None:
            raise ValueError("window features need a task time column (cutoffs)")
        anchors = pd.DataFrame(
            {
                _ROW: np.arange(len(table.df), dtype=np.int64),
                _ENT: table.df[task.entity_col].to_numpy(),
                _CUT: pd.to_datetime(table.df[task.time_col].to_numpy()),
            }
        )
        own, linked = find_paths(db, task.entity_table)
        if not self.cfg.linked:
            linked = []
        lookback = max(self.cfg.days)
        labels = path_labels([*own, *linked])
        con = duckdb.connect()
        try:
            con.register("anchors", anchors)
            parts: list[pd.DataFrame] = []
            for p, label in zip(own, labels):
                parts.append(self._own(con, db, p, label, lookback))
            for p, label in zip(linked, labels[len(own) :]):
                parts.append(self._linked(con, db, p, label, lookback, len(anchors)))
        finally:
            con.close()
        out = pd.DataFrame(index=pd.RangeIndex(len(anchors)))
        for part in parts:
            out = out.join(part.set_index(_ROW), how="left")
        return out

    def _events(
        self, con: duckdb.DuckDBPyConnection, db: Database, name: str
    ) -> tuple[str, list[str]]:
        t = db.table_dict[name]
        keep = None if self.cfg.columns is None else self.cfg.columns.get(name, [])
        cols = _numeric_columns(t, keep)
        view = f"ev_{sorted(db.table_dict).index(name)}"
        # `_ORD` (the row's position in the table) breaks timestamp ties in
        # last-k, so equal-time rows always fill the same slots.
        con.register(view, t.df.assign(**{_ORD: np.arange(len(t.df))}))
        return view, cols

    def _ranked(
        self,
        view: str,
        t: Table,
        fkey: str,
        key_expr: str,
        lookback: int,
        source: str,
    ) -> str:
        """Event rows inside the lookback, ranked newest-first per anchor and key.

        `source` provides `a.{_ROW}` and `a.{_CUT}`: the anchors, or one row per
        anchor and linked entity.
        """
        tc = _q(t.time_col)
        return f"""
        SELECT a.{_ROW}, a.{_CUT}, {key_expr} AS __key, ev.*,
               row_number() OVER (
                 PARTITION BY a.{_ROW}, {key_expr}
                 ORDER BY ev.{tc} DESC, ev.{_ORD} DESC
               ) AS __rk
        FROM {source} a
        JOIN {view} ev ON ev.{_q(fkey)} = {key_expr}
          AND ev.{tc} < a.{_CUT} AND ev.{tc} >= a.{_CUT} - INTERVAL {lookback} DAY
        """

    def _own(
        self,
        con: duckdb.DuckDBPyConnection,
        db: Database,
        p: OwnPath,
        label: str,
        lookback: int,
    ) -> pd.DataFrame:
        view, cols = self._events(con, db, p.events)
        t = db.table_dict[p.events]
        prefix = f"win[{label}]."
        sel = ",\n".join(_summary_sql(self.cfg, cols, t.time_col, prefix))
        ranked = self._ranked(view, t, p.fkey, f"a.{_ENT}", lookback, "anchors")
        sql = f"""
        WITH e AS ({ranked})
        SELECT a.{_ROW}, {sel}
        FROM anchors a LEFT JOIN e ON e.{_ROW} = a.{_ROW}
        GROUP BY a.{_ROW}, a.{_CUT}
        """
        return con.sql(sql).df()

    def _linked(
        self,
        con: duckdb.DuckDBPyConnection,
        db: Database,
        p: LinkedPath,
        label: str,
        lookback: int,
        n_rows: int,
    ) -> pd.DataFrame:
        view, cols = self._events(con, db, p.events)
        t = db.table_dict[p.events]
        link = db.table_dict[p.link]
        lview = f"ln_{sorted(db.table_dict).index(p.link)}"
        con.register(lview, link.df)
        link_time = (
            f" AND l.{_q(link.time_col)} < a.{_CUT}"
            if link.time_col is not None
            else ""
        )
        # One row per anchor and distinct linked entity, so a link listed twice
        # is not counted twice, and a linked entity with no recent events still
        # counts (as zero rows) in the combined summaries.
        con.sql(f"""
        CREATE OR REPLACE TEMP TABLE lk AS
        SELECT DISTINCT a.{_ROW}, a.{_CUT}, l.{_q(p.dst)} AS __key
        FROM anchors a JOIN {lview} l ON l.{_q(p.src)} = a.{_ENT}{link_time}
        WHERE l.{_q(p.dst)} IS NOT NULL
        """)
        inner = "__nb."
        sel = ",\n".join(_summary_sql(self.cfg, cols, t.time_col, inner))
        ranked = self._ranked(view, t, p.fkey, "a.__key", lookback, "lk")
        per_linked = con.sql(f"""
        WITH e AS ({ranked})
        SELECT a.{_ROW}, a.__key, {sel}
        FROM lk a LEFT JOIN e ON e.{_ROW} = a.{_ROW} AND e.__key = a.__key
        GROUP BY a.{_ROW}, a.__key, a.{_CUT}
        """).df()
        n_links = per_linked.groupby(_ROW).size()
        prefix = f"win[{label}]."
        stats = [c for c in per_linked.columns if c.startswith(inner)]
        g = per_linked.groupby(_ROW)
        out = pd.concat(
            [
                g[stats]
                .mean()
                .rename(columns=lambda c: prefix + c[len(inner) :] + "_mean_linked"),
                g[stats]
                .max()
                .rename(columns=lambda c: prefix + c[len(inner) :] + "_max_linked"),
            ],
            axis=1,
        )
        for d in self.cfg.days:
            active = per_linked[f"{inner}count_{d}d"] > 0
            out[f"{prefix}n_linked_active_{d}d"] = active.groupby(
                per_linked[_ROW]
            ).sum()
        out[f"{prefix}n_linked"] = n_links
        out = out.reindex(pd.RangeIndex(n_rows))
        return out.rename_axis(_ROW).reset_index()


def _attach(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    if len(df) != len(feats):
        raise ValueError(
            f"window features: row mismatch df={len(df)} feats={len(feats)}"
        )
    out = df.reset_index(drop=True).copy()
    feats = feats.reset_index(drop=True)
    for c in feats.columns:
        out[c] = pd.to_numeric(feats[c], errors="coerce").astype("float64")
    return out
