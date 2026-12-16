"""Model-facing interface to relational fitting and prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd
from relarena_core.results import TrialResult
from relarena_core.userdb import FittedPredictor, PredictiveContext, PredictiveQuery


class TabPFNRel:
    """Fit a relational context with local or hosted TabPFN inference."""

    def __init__(
        self,
        *,
        model: Literal[
            "client",
            "local",
            "local-2026-08-15",
            "client-2026-08-15",
            "client-2026-09-18",
            "client-2026-09-28",
            "local-2026-09-28",
            "client-2026-12-01",
            "client-windows",
            "local-windows",
        ],
    ) -> None:
        """Select the inference backend.

        Args:
            model: `"client"` (hosted API) or `"local"` for the latest recipe; a
                dated selector such as `"client-2026-12-01"` pins one;
                `"client-windows"` / `"local-windows"` add rolling time windows
                over linked tables (see `tabpfn_rel.windows`).
        """
        if model not in (
            "client",
            "local",
            "local-2026-08-15",
            "client-2026-08-15",
            "client-2026-09-18",
            "client-2026-09-28",
            "local-2026-09-28",
            "client-2026-12-01",
            "client-windows",
            "local-windows",
        ):
            raise ValueError(
                "model must be 'client', 'local', 'local-2026-08-15', "
                "'client-2026-08-15', "
                "'client-2026-09-18', 'client-2026-09-28', "
                "'local-2026-09-28', 'client-2026-12-01', 'client-windows', "
                "or 'local-windows'."
            )
        self._model = {
            "client": "tabpfn-rel-client-latest",
            "local": "tabpfn-rel-local-latest",
        }.get(model, f"tabpfn-rel-{model}")
        self._fitted: FittedPredictor | None = None

    @property
    def trials(self) -> list[TrialResult] | None:
        """Return tuning results, or None when no tuning has completed."""
        return None if self._fitted is None else self._fitted.trials

    @property
    def config(self) -> dict[str, Any] | None:
        """Return the fitted configuration, or None before a successful fit."""
        return None if self._fitted is None else self._fitted.config

    def fit(
        self,
        context: PredictiveContext,
        *,
        n_trials: int = 0,
        seed: int = 0,
        cache_dir: str | Path | None = None,
    ) -> TabPFNRel:
        """Fit a model on the context and return self.

        Args:
            context: The database and training task.
            n_trials: Tuning trials; `0` fits the default configuration. Hosted
                trials use API quota.
            seed: Random seed for tuning and fitting.
            cache_dir: Directory for cached DFS features, reused by `predict`.
        """
        self._fitted = None
        self._fitted = context.fit(
            self._model, n_trials=n_trials, seed=seed, cache_dir=cache_dir
        )
        return self

    def predict(
        self, query: PredictiveQuery, *, cache_dir: str | Path | None = None
    ) -> pd.DataFrame:
        """Predict the query's entities and timestamp using the fitted context.

        Args:
            query: The entities and anchor timestamp to predict.
            cache_dir: Feature cache; `None` reuses the one passed to `fit`.

        Returns:
            One row per entity: the time and entity columns and `<target_col>_pred`.
        """
        if self._fitted is None:
            raise RuntimeError("Call fit(...) before predict().")
        return self._fitted.predict(query, cache_dir=cache_dir)
