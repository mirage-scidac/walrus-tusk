from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from walrus_tusk.core.latent_projection import LatentEmbeddingTable, load_latent_embedding


@dataclass(frozen=True)
class ProbeResult:
    config_id: str
    continuous_target: str | None
    r2: float | None
    binary_target: str | None
    accuracy: float | None
    auc: float | None
    train_trajectories: int
    test_trajectories: int
    status: str


def _numeric_columns(table: LatentEmbeddingTable) -> list[str]:
    return sorted(
        name
        for name, values in table.columns.items()
        if np.issubdtype(np.asarray(values).dtype, np.number)
    )


def _choose_continuous_target(table: LatentEmbeddingTable, requested: str | None) -> str:
    if requested is None:
        raise ValueError(
            "A continuous target column is required (--continuous-target). "
            f"Numeric columns in {table.path}: {_numeric_columns(table)}"
        )
    if requested not in table.columns:
        raise KeyError(
            f"Continuous target {requested!r} not found in {table.path}. "
            f"Numeric columns: {_numeric_columns(table)}"
        )
    return requested


def _trajectory_split(
    trajectory_id: np.ndarray,
    *,
    test_fraction: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(sorted(set(str(value) for value in trajectory_id)))
    if ids.size < 2:
        mask = np.ones(trajectory_id.shape[0], dtype=bool)
        return mask, mask
    rng = np.random.default_rng(random_state)
    shuffled = ids.copy()
    rng.shuffle(shuffled)
    test_count = max(1, int(round(ids.size * test_fraction)))
    test_count = min(test_count, ids.size - 1)
    test_ids = set(shuffled[:test_count])
    test_mask = np.asarray([str(value) in test_ids for value in trajectory_id])
    train_mask = ~test_mask
    return train_mask, test_mask


def _linear_regression_r2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> float:
    try:
        from sklearn.linear_model import LinearRegression  # type: ignore
        from sklearn.metrics import r2_score  # type: ignore
    except ModuleNotFoundError:
        x_train_aug = np.concatenate([x_train, np.ones((x_train.shape[0], 1))], axis=1)
        x_test_aug = np.concatenate([x_test, np.ones((x_test.shape[0], 1))], axis=1)
        coef, *_ = np.linalg.lstsq(x_train_aug, y_train, rcond=None)
        pred = x_test_aug @ coef
        denom = float(np.sum((y_test - y_test.mean()) ** 2))
        return float(1.0 - np.sum((y_test - pred) ** 2) / denom) if denom > 0 else float("nan")
    model = LinearRegression()
    model.fit(x_train, y_train)
    return float(r2_score(y_test, model.predict(x_test)))


def _labels_from_threshold(
    table: LatentEmbeddingTable,
    *,
    initiation_column: str,
    threshold: float,
) -> np.ndarray:
    if initiation_column not in table.columns:
        raise KeyError(
            f"Initiation column {initiation_column!r} not found in {table.path}. "
            f"Available columns: {sorted(table.columns)}"
        )
    values = np.asarray(table.columns[initiation_column], dtype=np.float32)
    labels = np.zeros(values.shape[0], dtype=np.int64)
    for trajectory in sorted(set(table.trajectory_id)):
        mask = table.trajectory_id == trajectory
        order = np.argsort(table.timestep[mask])
        indices = np.flatnonzero(mask)[order]
        crosses = np.flatnonzero(values[indices] >= threshold)
        if crosses.size:
            labels[indices[crosses[0] :]] = 1
    return labels


def _binary_metrics(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[float | None, float | None, str | None]:
    if len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
        return None, None, "binary target has only one class in train or test split"
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.metrics import accuracy_score, roc_auc_score  # type: ignore
    except ModuleNotFoundError:
        return None, None, "sklearn is required for binary logistic probe"
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    score = model.predict_proba(x_test)[:, 1]
    return float(accuracy_score(y_test, pred)), float(roc_auc_score(y_test, score)), None


def _finite_rows(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones(arrays[0].shape[0], dtype=bool)
    for array in arrays:
        if array.ndim == 1:
            mask &= np.isfinite(array)
        else:
            mask &= np.isfinite(array).all(axis=1)
    return mask


def probe_latent_decodability(
    *,
    embedding_files: Iterable[str | Path],
    output_csv: str | Path | None = None,
    continuous_target: str | None = None,
    initiation_column: str | None = None,
    initiation_threshold: float | None = None,
    test_fraction: float = 0.25,
    random_state: int = 0,
) -> dict[str, Any]:
    if not (0.0 < test_fraction < 1.0):
        raise ValueError("test_fraction must be between 0 and 1")
    tables = [load_latent_embedding(path) for path in embedding_files]
    if not tables:
        raise ValueError("At least one embeddings file is required.")

    results: list[ProbeResult] = []
    for table in tables:
        target_name = _choose_continuous_target(table, continuous_target)
        y = np.asarray(table.columns[target_name], dtype=np.float32)
        x = np.asarray(table.embedding, dtype=np.float32)
        finite = _finite_rows(x, y)
        train_mask, test_mask = _trajectory_split(
            table.trajectory_id,
            test_fraction=test_fraction,
            random_state=random_state,
        )
        train = train_mask & finite
        test = test_mask & finite
        if train.sum() < 1 or test.sum() < 1:
            raise ValueError(f"Not enough finite train/test rows for {table.path}")
        r2 = _linear_regression_r2(x[train], y[train], x[test], y[test])

        accuracy = None
        auc = None
        binary_target = None
        status_parts = ["continuous_ok"]
        if initiation_column is not None or initiation_threshold is not None:
            if initiation_column is None or initiation_threshold is None:
                raise ValueError(
                    "Both initiation_column and initiation_threshold are required for binary probes."
                )
            binary_target = f"{initiation_column}>={initiation_threshold:g}"
            labels = _labels_from_threshold(
                table,
                initiation_column=initiation_column,
                threshold=initiation_threshold,
            )
            finite_binary = _finite_rows(x, labels.astype(np.float32))
            train_binary = train_mask & finite_binary
            test_binary = test_mask & finite_binary
            accuracy, auc, binary_status = _binary_metrics(
                x[train_binary],
                labels[train_binary],
                x[test_binary],
                labels[test_binary],
            )
            status_parts.append(binary_status or "binary_ok")
        else:
            status_parts.append("binary_skipped_no_initiation_threshold")

        results.append(
            ProbeResult(
                config_id=table.config_id,
                continuous_target=target_name,
                r2=r2,
                binary_target=binary_target,
                accuracy=accuracy,
                auc=auc,
                train_trajectories=len(set(table.trajectory_id[train_mask])),
                test_trajectories=len(set(table.trajectory_id[test_mask])),
                status="; ".join(status_parts),
            )
        )

    rows = [result.__dict__ for result in results]
    if output_csv is not None:
        path = Path(output_csv).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return {
        "results": rows,
        "output_csv": str(Path(output_csv).expanduser().resolve()) if output_csv is not None else None,
    }
