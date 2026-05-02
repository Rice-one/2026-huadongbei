from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from factor import generate_factors


TARGETS = ("Ret5", "Ret60")
DEFAULT_DATASET_GROUP = "crypto"
DATASET_GROUP_ALIASES = {
    "unknown": tuple(f"dataset{i}" for i in range(0, 6)),
    "crypto": tuple(f"dataset{i}" for i in range(6, 20)),
    "virtual": tuple(f"dataset{i}" for i in range(6, 20)),
    "star": tuple(f"dataset{i}" for i in range(20, 30)),
    "all": tuple(f"dataset{i}" for i in range(30)),
}
REGIME_FEATURES = (
    {"name": "ret_std_60", "index": 73, "abs": False},
    {"name": "abs_ret_mean_60", "index": 74, "abs": False},
    {"name": "range_mean_60", "index": 75, "abs": False},
    {"name": "abs_vol_z_60", "index": 78, "abs": True},
    {"name": "range_rel_60", "index": 79, "abs": False},
    {"name": "ret_std_120", "index": 81, "abs": False},
    {"name": "abs_ret_mean_120", "index": 82, "abs": False},
    {"name": "range_mean_120", "index": 83, "abs": False},
    {"name": "abs_vol_z_120", "index": 86, "abs": True},
    {"name": "range_rel_120", "index": 87, "abs": False},
)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_feature_selection(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"enabled": False, "selected_indices": None}
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    selected = np.asarray(config["selected_indices"], dtype=np.int64)
    if selected.ndim != 1 or len(selected) == 0:
        raise ValueError(f"feature selection file has no selected indices: {path}")
    return {
        "enabled": True,
        "path": str(path),
        "selected_indices": selected,
        "selected_count": int(len(selected)),
        "source": config,
    }


def parse_datasets(value: str | None, all_datasets: list[str]) -> list[str]:
    if value is None:
        value = DEFAULT_DATASET_GROUP
    value = value.strip().lower()
    if value == "all":
        return all_datasets
    if value in DATASET_GROUP_ALIASES:
        return [dataset for dataset in DATASET_GROUP_ALIASES[value] if dataset in all_datasets]

    out: list[str] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item in DATASET_GROUP_ALIASES:
            out.extend(dataset for dataset in DATASET_GROUP_ALIASES[item] if dataset in all_datasets)
            continue
        if item.startswith("dataset"):
            out.append(item)
        else:
            out.append(f"dataset{int(item)}")

    deduped: list[str] = []
    seen: set[str] = set()
    for dataset in out:
        if dataset not in seen:
            deduped.append(dataset)
            seen.add(dataset)
    return deduped


def load_arrays(config: dict[str, Any], data_dir: Path, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    ohlcv_file = data_dir / config["ohlcv_file_template"].format(dataset=dataset)
    intervals_file = data_dir / config["extreme_file_template"].format(dataset=dataset)
    if not ohlcv_file.exists():
        raise FileNotFoundError(f"missing ohlcv file: {ohlcv_file}")
    if not intervals_file.exists():
        raise FileNotFoundError(f"missing intervals file: {intervals_file}")
    return np.load(ohlcv_file, mmap_mode="r"), np.load(intervals_file, mmap_mode="r")


def build_extreme_mask(index_values: np.ndarray, intervals: np.ndarray) -> np.ndarray:
    mask = np.zeros(index_values.shape[0], dtype=bool)
    if len(index_values) == 0 or len(intervals) == 0:
        return mask

    left_bound = int(index_values[0])
    right_bound = int(index_values[-1])
    for left, right in np.asarray(intervals):
        left = int(left)
        right = int(right)
        if right < left_bound or left > right_bound:
            continue
        start = np.searchsorted(index_values, left, side="left")
        end = np.searchsorted(index_values, right, side="right")
        if end > start:
            mask[start:end] = True
    return mask


def sample_indices(mask: np.ndarray, max_count: int, rng: np.random.Generator) -> np.ndarray:
    indices = np.flatnonzero(mask)
    if max_count <= 0 or len(indices) <= max_count:
        return indices
    return np.sort(rng.choice(indices, size=max_count, replace=False))


def pearson_ic(predictions: np.ndarray, labels: np.ndarray) -> float:
    if predictions.shape[0] < 2:
        return float("nan")
    pred = np.nan_to_num(predictions.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    label = np.nan_to_num(labels.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    pred = pred - pred.mean()
    label = label - label.mean()
    denom = np.sqrt((pred**2).sum() * (label**2).sum())
    if denom == 0:
        return float("nan")
    return float((pred * label).sum() / denom)


def transform_targets(
    fit_labels: np.ndarray,
    train_labels: np.ndarray,
    val_labels: np.ndarray,
    method: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_out = train_labels.astype(np.float32, copy=True)
    val_out = val_labels.astype(np.float32, copy=True)
    metadata: dict[str, Any] = {"method": method, "targets": {}}

    if method == "raw":
        return train_out, val_out, metadata

    for target_idx, target_name in enumerate(TARGETS):
        y_fit = fit_labels[:, target_idx].astype(np.float64)
        y_train = train_labels[:, target_idx].astype(np.float64)
        y_val = val_labels[:, target_idx].astype(np.float64)

        if method == "zscore":
            center = float(np.mean(y_fit))
            scale = float(np.std(y_fit))
            if not np.isfinite(scale) or scale < 1e-12:
                scale = 1.0
            train_col = (y_train - center) / scale
            val_col = (y_val - center) / scale
            train_out[:, target_idx] = np.clip(train_col, -10.0, 10.0).astype(np.float32)
            val_out[:, target_idx] = np.clip(val_col, -10.0, 10.0).astype(np.float32)
            metadata["targets"][target_name] = {"center": center, "scale": scale}

        elif method == "rank":
            n = len(y_fit)
            if n < 2:
                train_out[:, target_idx] = 0.0
                val_out[:, target_idx] = 0.0
                metadata["targets"][target_name] = {"rows": n}
                continue

            sorted_fit = np.sort(y_fit, kind="mergesort")
            train_cdf = np.searchsorted(sorted_fit, y_train, side="right").astype(np.float64) / n
            val_cdf = np.searchsorted(sorted_fit, y_val, side="right").astype(np.float64) / n
            train_cdf = np.clip(train_cdf, 0.0, 1.0)
            val_cdf = np.clip(val_cdf, 0.0, 1.0)
            train_out[:, target_idx] = (2.0 * train_cdf - 1.0).astype(np.float32)
            val_out[:, target_idx] = (2.0 * val_cdf - 1.0).astype(np.float32)
            metadata["targets"][target_name] = {"rows": n}

        else:
            raise ValueError(f"unsupported target transform: {method}")

    return train_out, val_out, metadata


def regime_feature_matrix(features: np.ndarray) -> np.ndarray:
    parts: list[np.ndarray] = []
    for spec in REGIME_FEATURES:
        col = features[:, int(spec["index"])].astype(np.float32, copy=False)
        if bool(spec["abs"]):
            col = np.abs(col).astype(np.float32)
        parts.append(col)
    return np.column_stack(parts).astype(np.float32, copy=False)


def regime_score(features: np.ndarray, dataset_config: dict[str, Any]) -> np.ndarray:
    matrix = regime_feature_matrix(features).astype(np.float64, copy=False)
    center = np.asarray(dataset_config["center"], dtype=np.float64)
    scale = np.asarray(dataset_config["scale"], dtype=np.float64)
    standardized = (matrix - center) / scale
    standardized[~np.isfinite(standardized)] = np.nan

    valid = np.isfinite(standardized)
    score = np.full(features.shape[0], -np.inf, dtype=np.float64)
    if standardized.shape[1] > 0:
        safe_values = np.where(valid, standardized, -np.inf)
        score = np.max(safe_values, axis=1)
    return score.astype(np.float32)


def build_regime_config(
    train_x: np.ndarray,
    train_dataset_ids: np.ndarray,
    datasets: list[str],
    quantile: float,
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "description": "High-volatility proxy fitted on sampled training rows. High-vol rows keep model direction; low-vol rows are post-processed.",
        "quantile": quantile,
        "features": REGIME_FEATURES,
        "datasets": {},
    }
    for dataset in datasets:
        dataset_mask = train_dataset_ids == dataset
        matrix = regime_feature_matrix(train_x[dataset_mask]).astype(np.float64, copy=False)
        center = np.nanmedian(matrix, axis=0)
        upper = np.nanpercentile(matrix, 75, axis=0)
        scale = upper - center
        scale[~np.isfinite(scale) | (np.abs(scale) < 1e-12)] = 1.0

        temp_config = {"center": center.tolist(), "scale": scale.tolist(), "threshold": 0.0}
        scores = regime_score(train_x[dataset_mask], temp_config)
        finite_scores = scores[np.isfinite(scores)]
        threshold = float(np.quantile(finite_scores, quantile)) if len(finite_scores) else float("inf")
        config["datasets"][dataset] = {
            "center": center.tolist(),
            "scale": scale.tolist(),
            "threshold": threshold,
        }
    return config


def apply_regime_postprocess(
    predictions: np.ndarray,
    features: np.ndarray,
    dataset_ids: np.ndarray,
    regime_config: dict[str, Any],
    low_regime_action: str,
) -> tuple[np.ndarray, np.ndarray]:
    adjusted = predictions.copy()
    high_regime = np.zeros(predictions.shape[0], dtype=bool)

    for dataset, dataset_config in regime_config["datasets"].items():
        dataset_mask = dataset_ids == dataset
        if not np.any(dataset_mask):
            continue
        scores = regime_score(features[dataset_mask], dataset_config)
        high = scores >= float(dataset_config["threshold"])
        high_regime[dataset_mask] = high

    low_regime = ~high_regime
    if low_regime_action == "negate":
        adjusted[low_regime] *= -1.0
    elif low_regime_action == "zero":
        adjusted[low_regime] = 0.0
    else:
        raise ValueError(f"unsupported low regime action: {low_regime_action}")
    return adjusted.astype(np.float32, copy=False), high_regime


def collect_samples(
    config: dict[str, Any],
    data_dir: Path,
    datasets: list[str],
    rng: np.random.Generator,
    val_fraction: float,
    gap: int,
    max_normal_train_per_dataset: int,
    max_extreme_train_per_dataset: int,
    max_val_per_dataset: int,
    extreme_weight: float,
    target_transform: str,
    selected_feature_indices: np.ndarray | None,
) -> dict[str, np.ndarray]:
    train_x_parts: list[np.ndarray] = []
    train_y_parts: list[np.ndarray] = []
    train_y_model_parts: list[np.ndarray] = []
    train_w_parts: list[np.ndarray] = []
    train_dataset_parts: list[np.ndarray] = []
    train_row_parts: list[np.ndarray] = []
    train_extreme_parts: list[np.ndarray] = []
    val_x_parts: list[np.ndarray] = []
    val_y_parts: list[np.ndarray] = []
    val_y_model_parts: list[np.ndarray] = []
    val_dataset_parts: list[np.ndarray] = []
    val_row_parts: list[np.ndarray] = []
    val_extreme_parts: list[np.ndarray] = []
    transform_parts: dict[str, Any] = {}

    for dataset in datasets:
        ohlcv, intervals = load_arrays(config, data_dir, dataset)
        n = int(ohlcv.shape[0])
        val_start = int(n * (1.0 - val_fraction))
        train_end = max(0, val_start - gap)

        print(f"[data] {dataset}: rows={n}, train_end={train_end}, val_start={val_start}", flush=True)

        inputs = np.asarray(ohlcv[:, 1:6], dtype=np.float32)
        labels = np.asarray(ohlcv[:, 6:8], dtype=np.float32)
        features = generate_factors(dataset, inputs)
        original_feature_count = int(features.shape[1])
        if selected_feature_indices is not None:
            features = features[:, selected_feature_indices]

        index_values = np.asarray(ohlcv[:, 0], dtype=np.int64)
        extreme = build_extreme_mask(index_values, intervals)
        finite_labels = np.isfinite(labels).all(axis=1)

        row_ids = np.arange(n)
        train_base = (row_ids < train_end) & finite_labels
        val_base = (row_ids >= val_start) & finite_labels

        train_normal = sample_indices(train_base & ~extreme, max_normal_train_per_dataset, rng)
        train_extreme = sample_indices(train_base & extreme, max_extreme_train_per_dataset, rng)
        train_idx = np.sort(np.concatenate([train_normal, train_extreme]))

        val_idx = sample_indices(val_base, max_val_per_dataset, rng)

        if len(train_idx) == 0:
            raise RuntimeError(f"{dataset} produced no training rows")
        if len(val_idx) == 0:
            raise RuntimeError(f"{dataset} produced no validation rows")

        weights = np.ones(len(train_idx), dtype=np.float32)
        weights[extreme[train_idx]] = np.float32(extreme_weight)
        fit_labels = labels[train_base]
        train_labels = labels[train_idx]
        val_labels = labels[val_idx]
        train_labels_model, val_labels_model, transform_metadata = transform_targets(
            fit_labels=fit_labels,
            train_labels=train_labels,
            val_labels=val_labels,
            method=target_transform,
        )
        transform_parts[dataset] = transform_metadata

        train_x_parts.append(np.asarray(features[train_idx], dtype=np.float32))
        train_y_parts.append(train_labels)
        train_y_model_parts.append(train_labels_model)
        train_w_parts.append(weights)
        train_dataset_parts.append(np.full(len(train_idx), dataset, dtype=object))
        train_row_parts.append(train_idx.astype(np.int64, copy=False))
        train_extreme_parts.append(extreme[train_idx])
        val_x_parts.append(np.asarray(features[val_idx], dtype=np.float32))
        val_y_parts.append(val_labels)
        val_y_model_parts.append(val_labels_model)
        val_dataset_parts.append(np.full(len(val_idx), dataset, dtype=object))
        val_row_parts.append(val_idx.astype(np.int64, copy=False))
        val_extreme_parts.append(extreme[val_idx])

        print(
            "[sample] "
            f"{dataset}: train={len(train_idx)} "
            f"(normal={len(train_normal)}, extreme={len(train_extreme)}), "
            f"val={len(val_idx)}",
            flush=True,
        )

    return {
        "train_x": np.concatenate(train_x_parts, axis=0),
        "train_y": np.concatenate(train_y_parts, axis=0),
        "train_y_model": np.concatenate(train_y_model_parts, axis=0),
        "train_w": np.concatenate(train_w_parts, axis=0),
        "train_dataset": np.concatenate(train_dataset_parts, axis=0),
        "train_row": np.concatenate(train_row_parts, axis=0),
        "train_extreme": np.concatenate(train_extreme_parts, axis=0),
        "val_x": np.concatenate(val_x_parts, axis=0),
        "val_y": np.concatenate(val_y_parts, axis=0),
        "val_y_model": np.concatenate(val_y_model_parts, axis=0),
        "val_dataset": np.concatenate(val_dataset_parts, axis=0),
        "val_row": np.concatenate(val_row_parts, axis=0),
        "val_extreme": np.concatenate(val_extreme_parts, axis=0),
        "target_transform": transform_parts,
        "original_feature_count": np.asarray([original_feature_count], dtype=np.int64),
    }


def train_one_model(
    train_x: np.ndarray,
    train_y: np.ndarray,
    train_w: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    val_y_metric: np.ndarray,
    params: dict[str, Any],
    eval_metric: str,
    num_boost_round: int,
    early_stopping_rounds: int,
    log_period: int = 25,
) -> lgb.Booster:
    train_set = lgb.Dataset(train_x, label=train_y, weight=train_w, free_raw_data=False)
    valid_set = lgb.Dataset(val_x, label=val_y, reference=train_set, free_raw_data=False)
    feval = None
    if eval_metric == "ic":
        metric_labels = val_y_metric.astype(np.float64, copy=True)

        def feval(predictions: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
            return "ic", pearson_ic(predictions, metric_labels), True

    callbacks = [
        lgb.log_evaluation(period=log_period),
        lgb.early_stopping(
            stopping_rounds=early_stopping_rounds,
            first_metric_only=True,
            verbose=True,
        ),
    ]
    return lgb.train(
        params=params,
        train_set=train_set,
        num_boost_round=num_boost_round,
        valid_sets=[valid_set],
        valid_names=["valid"],
        feval=feval,
        callbacks=callbacks,
    )


def evaluate_predictions(
    predictions: np.ndarray,
    labels: np.ndarray,
    dataset_ids: np.ndarray,
    extreme_mask: np.ndarray,
    datasets: list[str],
) -> dict[str, Any]:
    detail: dict[str, dict[str, dict[str, float]]] = {}
    for dataset in datasets:
        dataset_mask = dataset_ids == dataset
        detail[dataset] = {}
        for subset_name, subset_mask in {
            "normal": dataset_mask & ~extreme_mask,
            "extreme": dataset_mask & extreme_mask,
        }.items():
            detail[dataset][subset_name] = {}
            for target_idx, target_name in enumerate(TARGETS):
                detail[dataset][subset_name][target_name] = pearson_ic(
                    predictions[subset_mask, target_idx],
                    labels[subset_mask, target_idx],
                )

    summary: dict[str, float] = {}
    for subset_name in ("normal", "extreme"):
        for target_name in TARGETS:
            values = [
                detail[dataset][subset_name][target_name]
                for dataset in datasets
                if np.isfinite(detail[dataset][subset_name][target_name])
            ]
            summary[f"mean_{subset_name}_{target_name}"] = float(np.mean(values)) if values else float("nan")
    finite_summary = [value for value in summary.values() if np.isfinite(value)]
    summary["mean_ic"] = float(np.mean(finite_summary)) if finite_summary else float("nan")
    summary["min_ic"] = float(np.min(finite_summary)) if finite_summary else float("nan")
    return {"summary": summary, "detail": detail}


def build_walk_forward_splits(
    train_dataset_ids: np.ndarray,
    train_rows: np.ndarray,
    datasets: list[str],
    fold_count: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if fold_count <= 0:
        return []

    dataset_chunks: dict[str, list[np.ndarray]] = {}
    for dataset in datasets:
        dataset_positions = np.flatnonzero(train_dataset_ids == dataset)
        if len(dataset_positions) < fold_count + 1:
            dataset_chunks[dataset] = []
            continue
        order = dataset_positions[np.argsort(train_rows[dataset_positions], kind="mergesort")]
        dataset_chunks[dataset] = [chunk.astype(np.int64, copy=False) for chunk in np.array_split(order, fold_count + 1)]

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_idx in range(1, fold_count + 1):
        train_parts: list[np.ndarray] = []
        pred_parts: list[np.ndarray] = []
        for chunks in dataset_chunks.values():
            if len(chunks) <= fold_idx:
                continue
            train_parts.extend(chunks[:fold_idx])
            pred_parts.append(chunks[fold_idx])

        if not train_parts or not pred_parts:
            continue
        train_idx = np.sort(np.concatenate(train_parts))
        pred_idx = np.sort(np.concatenate(pred_parts))
        if len(train_idx) == 0 or len(pred_idx) == 0:
            continue
        splits.append((train_idx, pred_idx))
    return splits


def compute_oof_predictions(
    train_x: np.ndarray,
    train_y_model: np.ndarray,
    train_y_raw: np.ndarray,
    base_weights: np.ndarray,
    train_dataset_ids: np.ndarray,
    train_rows: np.ndarray,
    datasets: list[str],
    params: dict[str, Any],
    eval_metric: str,
    fold_count: int,
    num_boost_round: int,
    early_stopping_rounds: int,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, int]]]:
    splits = build_walk_forward_splits(
        train_dataset_ids=train_dataset_ids,
        train_rows=train_rows,
        datasets=datasets,
        fold_count=fold_count,
    )
    oof_predictions = np.full(train_y_model.shape, np.nan, dtype=np.float32)
    has_oof = np.zeros(train_y_model.shape[0], dtype=bool)
    fold_metadata: list[dict[str, int]] = []

    for fold_no, (fit_idx, pred_idx) in enumerate(splits, start=1):
        fold_metadata.append(
            {
                "fold": fold_no,
                "train_rows": int(len(fit_idx)),
                "prediction_rows": int(len(pred_idx)),
            }
        )
        print(
            f"[residual_oof] fold={fold_no}, train={len(fit_idx)}, predict={len(pred_idx)}",
            flush=True,
        )
        for target_idx, target_name in enumerate(TARGETS):
            print(f"[residual_oof] fold={fold_no}, target={target_name}", flush=True)
            booster = train_one_model(
                train_x=train_x[fit_idx],
                train_y=train_y_model[fit_idx, target_idx],
                train_w=base_weights[fit_idx],
                val_x=train_x[pred_idx],
                val_y=train_y_model[pred_idx, target_idx],
                val_y_metric=train_y_raw[pred_idx, target_idx],
                params=params,
                eval_metric=eval_metric,
                num_boost_round=num_boost_round,
                early_stopping_rounds=early_stopping_rounds,
                log_period=0,
            )
            oof_predictions[pred_idx, target_idx] = booster.predict(
                train_x[pred_idx], num_iteration=booster.best_iteration
            ).astype(np.float32)
        has_oof[pred_idx] = True

    return oof_predictions, has_oof, fold_metadata


def build_residual_pattern_weights(
    train_y_model: np.ndarray,
    oof_predictions: np.ndarray,
    has_oof: np.ndarray,
    train_dataset_ids: np.ndarray,
    train_extreme: np.ndarray,
    datasets: list[str],
    easy_quantile: float,
    hard_quantile: float,
    noisy_quantile: float,
    min_group_size: int,
    normal_weights: dict[str, float],
    extreme_weights: dict[str, float],
    min_weight: float,
    max_weight: float,
    normalize_group_weights: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    weights = np.ones(train_y_model.shape, dtype=np.float32)
    metadata: dict[str, Any] = {
        "grouping": "dataset_target_regime",
        "residual_scale": "model_target",
        "quantiles": {
            "easy": easy_quantile,
            "hard": hard_quantile,
            "noisy": noisy_quantile,
        },
        "weights": {
            "normal": normal_weights,
            "extreme": extreme_weights,
            "clip": [min_weight, max_weight],
            "normalize_group_weights": normalize_group_weights,
        },
        "groups": {},
    }

    for dataset in datasets:
        metadata["groups"][dataset] = {}
        dataset_mask = train_dataset_ids == dataset
        for target_idx, target_name in enumerate(TARGETS):
            metadata["groups"][dataset][target_name] = {}
            residual = np.abs(oof_predictions[:, target_idx] - train_y_model[:, target_idx])
            residual_valid = np.isfinite(residual) & has_oof

            for regime_name, regime_mask, regime_weights in (
                ("normal", ~train_extreme, normal_weights),
                ("extreme", train_extreme, extreme_weights),
            ):
                group_mask = dataset_mask & regime_mask & residual_valid
                group_idx = np.flatnonzero(group_mask)
                group_meta: dict[str, Any] = {"rows": int(len(group_idx)), "used": False}

                if len(group_idx) < min_group_size:
                    metadata["groups"][dataset][target_name][regime_name] = group_meta
                    continue

                group_residual = residual[group_idx].astype(np.float64, copy=False)
                q_easy, q_hard, q_noisy = np.quantile(
                    group_residual,
                    [easy_quantile, hard_quantile, noisy_quantile],
                )

                easy_mask = group_residual <= q_easy
                noisy_mask = group_residual > q_noisy
                hard_mask = (group_residual > q_hard) & ~noisy_mask
                middle_mask = ~(easy_mask | hard_mask | noisy_mask)

                target_weights = weights[group_idx, target_idx]
                target_weights[easy_mask] = np.float32(regime_weights["easy"])
                target_weights[middle_mask] = np.float32(regime_weights["middle"])
                target_weights[hard_mask] = np.float32(regime_weights["hard"])
                target_weights[noisy_mask] = np.float32(regime_weights["noisy"])
                raw_mean_weight = float(np.mean(target_weights))
                if normalize_group_weights and np.isfinite(raw_mean_weight) and raw_mean_weight > 1e-12:
                    target_weights = target_weights / np.float32(raw_mean_weight)
                weights[group_idx, target_idx] = target_weights

                group_meta.update(
                    {
                        "used": True,
                        "q_easy": float(q_easy),
                        "q_hard": float(q_hard),
                        "q_noisy": float(q_noisy),
                        "counts": {
                            "easy": int(np.sum(easy_mask)),
                            "middle": int(np.sum(middle_mask)),
                            "hard": int(np.sum(hard_mask)),
                            "noisy": int(np.sum(noisy_mask)),
                        },
                        "mean_residual": float(np.mean(group_residual)),
                        "raw_mean_weight": raw_mean_weight,
                        "final_mean_weight_before_global_clip": float(np.mean(target_weights)),
                    }
                )
                metadata["groups"][dataset][target_name][regime_name] = group_meta

    weights = np.clip(weights, min_weight, max_weight).astype(np.float32)
    metadata["coverage_rate"] = float(np.mean(has_oof)) if len(has_oof) else float("nan")
    return weights, metadata


def summarize_target_weights(
    weights_by_target: np.ndarray,
    train_extreme: np.ndarray,
) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for target_idx, target_name in enumerate(TARGETS):
        target_weights = weights_by_target[:, target_idx]
        summary[target_name] = {
            "mean": float(np.mean(target_weights)),
            "min": float(np.min(target_weights)),
            "max": float(np.max(target_weights)),
            "normal_mean": float(np.mean(target_weights[~train_extreme])) if np.any(~train_extreme) else float("nan"),
            "extreme_mean": float(np.mean(target_weights[train_extreme])) if np.any(train_extreme) else float("nan"),
        }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LightGBM baseline for Huadongbei 2026 C problem.")
    parser.add_argument("--config", default="c_dataset_config.json", help="Path to dataset config JSON.")
    parser.add_argument("--data-dir", default=None, help="Training data directory. Defaults to config dataset_dir.")
    parser.add_argument("--models-dir", default="models", help="Directory for LightGBM model files.")
    parser.add_argument(
        "--datasets",
        default=DEFAULT_DATASET_GROUP,
        help="Comma-separated datasets, e.g. 6,7,dataset8, or aliases: crypto/default, unknown, star, all.",
    )
    parser.add_argument(
        "--feature-selection",
        default=None,
        help="Path to a JSON file produced by select_factors_by_corr.py. Uses selected_indices to filter factors.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--gap", type=int, default=60)
    parser.add_argument("--max-normal-train-per-dataset", type=int, default=40000)
    parser.add_argument("--max-extreme-train-per-dataset", type=int, default=10000)
    parser.add_argument("--max-val-per-dataset", type=int, default=60000)
    parser.add_argument("--extreme-weight", type=float, default=1.0)
    parser.add_argument("--num-boost-round", type=int, default=1000)
    parser.add_argument("--early-stopping-rounds", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--min-data-in-leaf", type=int, default=1000)
    parser.add_argument("--feature-fraction", type=float, default=0.8)
    parser.add_argument("--bagging-fraction", type=float, default=0.8)
    parser.add_argument("--bagging-freq", type=int, default=1)
    parser.add_argument("--lambda-l2", type=float, default=1.0)
    parser.add_argument("--num-threads", type=int, default=16)
    parser.add_argument("--target-transform", choices=("raw", "zscore", "rank"), default="rank")
    parser.add_argument("--eval-metric", choices=("l2", "ic"), default="ic")
    parser.add_argument(
        "--use-residual-reweight",
        action="store_true",
        help="Train a second-stage model with dataset-target-regime residual pattern weights.",
    )
    parser.add_argument("--residual-folds", type=int, default=3)
    parser.add_argument("--residual-num-boost-round", type=int, default=300)
    parser.add_argument("--residual-early-stopping-rounds", type=int, default=40)
    parser.add_argument("--residual-min-group-size", type=int, default=200)
    parser.add_argument("--residual-easy-quantile", type=float, default=0.20)
    parser.add_argument("--residual-hard-quantile", type=float, default=0.80)
    parser.add_argument("--residual-noisy-quantile", type=float, default=0.95)
    parser.add_argument("--normal-easy-weight", type=float, default=0.75)
    parser.add_argument("--normal-middle-weight", type=float, default=1.00)
    parser.add_argument("--normal-hard-weight", type=float, default=1.15)
    parser.add_argument("--normal-noisy-weight", type=float, default=0.60)
    parser.add_argument("--extreme-easy-weight", type=float, default=0.90)
    parser.add_argument("--extreme-middle-weight", type=float, default=1.00)
    parser.add_argument("--extreme-hard-weight", type=float, default=1.25)
    parser.add_argument("--extreme-noisy-weight", type=float, default=0.55)
    parser.add_argument("--residual-min-weight", type=float, default=0.50)
    parser.add_argument("--residual-max-weight", type=float, default=1.40)
    parser.add_argument(
        "--no-normalize-residual-group-weights",
        dest="normalize_residual_group_weights",
        action="store_false",
        help="Do not rescale Easy/Middle/Hard/Noisy weights to mean 1 inside each dataset-target-regime group.",
    )
    parser.set_defaults(normalize_residual_group_weights=True)
    parser.add_argument("--stage1-ensemble-weight", type=float, default=0.50)
    parser.add_argument("--regime-quantile", type=float, default=0.9)
    parser.add_argument("--low-regime-action", choices=("negate", "zero"), default="zero")
    parser.add_argument("--use-regime", action="store_true", help="Also evaluate and save regime post-processing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < args.residual_easy_quantile < args.residual_hard_quantile < args.residual_noisy_quantile < 1.0):
        raise ValueError("residual quantiles must satisfy 0 < easy < hard < noisy < 1")
    if args.residual_min_weight <= 0 or args.residual_max_weight < args.residual_min_weight:
        raise ValueError("invalid residual weight clip bounds")
    if not (0.0 <= args.stage1_ensemble_weight <= 1.0):
        raise ValueError("--stage1-ensemble-weight must be between 0 and 1")

    config_path = Path(args.config)
    config = load_config(config_path)
    data_dir = Path(args.data_dir or config["dataset_dir"])
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    datasets = parse_datasets(args.datasets, config["dataset_names"])
    rng = np.random.default_rng(args.seed)
    feature_selection = load_feature_selection(Path(args.feature_selection) if args.feature_selection else None)
    selected_feature_indices = feature_selection["selected_indices"]
    if feature_selection["enabled"] and args.use_regime:
        raise ValueError("--use-regime is not compatible with --feature-selection because regime feature indices refer to the full factor matrix")

    samples = collect_samples(
        config=config,
        data_dir=data_dir,
        datasets=datasets,
        rng=rng,
        val_fraction=args.val_fraction,
        gap=args.gap,
        max_normal_train_per_dataset=args.max_normal_train_per_dataset,
        max_extreme_train_per_dataset=args.max_extreme_train_per_dataset,
        max_val_per_dataset=args.max_val_per_dataset,
        extreme_weight=args.extreme_weight,
        target_transform=args.target_transform,
        selected_feature_indices=selected_feature_indices,
    )

    train_x = samples["train_x"]
    train_y = samples["train_y"]
    train_y_model = samples["train_y_model"]
    train_w = samples["train_w"]
    val_x = samples["val_x"]
    val_y = samples["val_y"]
    val_y_model = samples["val_y_model"]
    regime_config: dict[str, Any] = {}
    if args.use_regime:
        regime_config = build_regime_config(
            train_x=train_x,
            train_dataset_ids=samples["train_dataset"],
            datasets=datasets,
            quantile=args.regime_quantile,
        )

    print(
        f"[matrix] train_x={train_x.shape}, val_x={val_x.shape}, "
        f"feature_count={train_x.shape[1]}",
        flush=True,
    )

    params: dict[str, Any] = {
        "objective": "regression",
        "metric": "None" if args.eval_metric == "ic" else "l2",
        "boosting_type": "gbdt",
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_data_in_leaf": args.min_data_in_leaf,
        "feature_fraction": args.feature_fraction,
        "bagging_fraction": args.bagging_fraction,
        "bagging_freq": args.bagging_freq,
        "lambda_l2": args.lambda_l2,
        "verbosity": -1,
        "seed": args.seed,
        "feature_fraction_seed": args.seed,
        "bagging_seed": args.seed,
        "data_random_seed": args.seed,
        "num_threads": args.num_threads,
        "force_row_wise": True,
    }

    base_weights_by_target = np.repeat(train_w[:, None], len(TARGETS), axis=1).astype(np.float32)
    final_weights_by_target = base_weights_by_target.copy()
    residual_weight_metadata: dict[str, Any] = {"enabled": False}

    stage1_train_predictions = np.zeros_like(train_y, dtype=np.float32)
    stage1_val_predictions = np.zeros_like(val_y, dtype=np.float32)
    stage2_train_predictions = np.zeros_like(train_y, dtype=np.float32)
    stage2_val_predictions = np.zeros_like(val_y, dtype=np.float32)
    train_predictions = np.zeros_like(train_y, dtype=np.float32)
    val_predictions = np.zeros_like(val_y, dtype=np.float32)
    model_files: dict[str, Any] = {}
    for target_idx, target_name in enumerate(TARGETS):
        print(f"[train_stage1] target={target_name}", flush=True)
        booster = train_one_model(
            train_x=train_x,
            train_y=train_y_model[:, target_idx],
            train_w=base_weights_by_target[:, target_idx],
            val_x=val_x,
            val_y=val_y_model[:, target_idx],
            val_y_metric=val_y[:, target_idx],
            params=params,
            eval_metric=args.eval_metric,
            num_boost_round=args.num_boost_round,
            early_stopping_rounds=args.early_stopping_rounds,
        )
        if args.use_residual_reweight:
            model_path = models_dir / f"lgb_{target_name.lower()}_stage1.txt"
        else:
            model_path = models_dir / f"lgb_{target_name.lower()}.txt"
        booster.save_model(str(model_path), num_iteration=booster.best_iteration)
        model_files[target_name] = {"stage1": str(model_path)} if args.use_residual_reweight else str(model_path)
        stage1_train_predictions[:, target_idx] = booster.predict(
            train_x, num_iteration=booster.best_iteration
        ).astype(np.float32)
        stage1_val_predictions[:, target_idx] = booster.predict(
            val_x, num_iteration=booster.best_iteration
        ).astype(np.float32)
        print(f"[save] {target_name} stage1: {model_path}", flush=True)

    if args.use_residual_reweight:
        oof_predictions, has_oof, oof_fold_metadata = compute_oof_predictions(
            train_x=train_x,
            train_y_model=train_y_model,
            train_y_raw=train_y,
            base_weights=train_w,
            train_dataset_ids=samples["train_dataset"],
            train_rows=samples["train_row"],
            datasets=datasets,
            params=params,
            eval_metric=args.eval_metric,
            fold_count=args.residual_folds,
            num_boost_round=args.residual_num_boost_round,
            early_stopping_rounds=args.residual_early_stopping_rounds,
        )
        residual_pattern_weights, residual_weight_metadata = build_residual_pattern_weights(
            train_y_model=train_y_model,
            oof_predictions=oof_predictions,
            has_oof=has_oof,
            train_dataset_ids=samples["train_dataset"],
            train_extreme=samples["train_extreme"],
            datasets=datasets,
            easy_quantile=args.residual_easy_quantile,
            hard_quantile=args.residual_hard_quantile,
            noisy_quantile=args.residual_noisy_quantile,
            min_group_size=args.residual_min_group_size,
            normal_weights={
                "easy": args.normal_easy_weight,
                "middle": args.normal_middle_weight,
                "hard": args.normal_hard_weight,
                "noisy": args.normal_noisy_weight,
            },
            extreme_weights={
                "easy": args.extreme_easy_weight,
                "middle": args.extreme_middle_weight,
                "hard": args.extreme_hard_weight,
                "noisy": args.extreme_noisy_weight,
            },
            min_weight=args.residual_min_weight,
            max_weight=args.residual_max_weight,
            normalize_group_weights=args.normalize_residual_group_weights,
        )
        final_weights_by_target = (base_weights_by_target * residual_pattern_weights).astype(np.float32)
        residual_weight_metadata.update(
            {
                "enabled": True,
                "folds": oof_fold_metadata,
                "target_weight_summary": summarize_target_weights(
                    final_weights_by_target,
                    samples["train_extreme"],
                ),
            }
        )
        print(
            "[residual_weight_summary]",
            json.dumps(residual_weight_metadata["target_weight_summary"], ensure_ascii=False, indent=2),
            flush=True,
        )

        for target_idx, target_name in enumerate(TARGETS):
            print(f"[train_stage2] target={target_name}", flush=True)
            booster = train_one_model(
                train_x=train_x,
                train_y=train_y_model[:, target_idx],
                train_w=final_weights_by_target[:, target_idx],
                val_x=val_x,
                val_y=val_y_model[:, target_idx],
                val_y_metric=val_y[:, target_idx],
                params=params,
                eval_metric=args.eval_metric,
                num_boost_round=args.num_boost_round,
                early_stopping_rounds=args.early_stopping_rounds,
            )
            stage2_path = models_dir / f"lgb_{target_name.lower()}_stage2.txt"
            booster.save_model(str(stage2_path), num_iteration=booster.best_iteration)
            compat_path = models_dir / f"lgb_{target_name.lower()}.txt"
            booster.save_model(str(compat_path), num_iteration=booster.best_iteration)
            model_files[target_name]["stage2"] = str(stage2_path)
            model_files[target_name]["compat_stage2"] = str(compat_path)
            stage2_train_predictions[:, target_idx] = booster.predict(
                train_x, num_iteration=booster.best_iteration
            ).astype(np.float32)
            stage2_val_predictions[:, target_idx] = booster.predict(
                val_x, num_iteration=booster.best_iteration
            ).astype(np.float32)
            print(f"[save] {target_name} stage2: {stage2_path}", flush=True)

        stage1_weight = np.float32(args.stage1_ensemble_weight)
        stage2_weight = np.float32(1.0 - args.stage1_ensemble_weight)
        train_predictions = stage1_weight * stage1_train_predictions + stage2_weight * stage2_train_predictions
        val_predictions = stage1_weight * stage1_val_predictions + stage2_weight * stage2_val_predictions
    else:
        train_predictions = stage1_train_predictions
        val_predictions = stage1_val_predictions

    train_scores = evaluate_predictions(
        predictions=train_predictions,
        labels=train_y,
        dataset_ids=samples["train_dataset"],
        extreme_mask=samples["train_extreme"],
        datasets=datasets,
    )
    stage1_train_scores = evaluate_predictions(
        predictions=stage1_train_predictions,
        labels=train_y,
        dataset_ids=samples["train_dataset"],
        extreme_mask=samples["train_extreme"],
        datasets=datasets,
    )
    stage1_val_scores = evaluate_predictions(
        predictions=stage1_val_predictions,
        labels=val_y,
        dataset_ids=samples["val_dataset"],
        extreme_mask=samples["val_extreme"],
        datasets=datasets,
    )
    stage2_train_scores: dict[str, Any] | None = None
    stage2_val_scores: dict[str, Any] | None = None
    if args.use_residual_reweight:
        stage2_train_scores = evaluate_predictions(
            predictions=stage2_train_predictions,
            labels=train_y,
            dataset_ids=samples["train_dataset"],
            extreme_mask=samples["train_extreme"],
            datasets=datasets,
        )
        stage2_val_scores = evaluate_predictions(
            predictions=stage2_val_predictions,
            labels=val_y,
            dataset_ids=samples["val_dataset"],
            extreme_mask=samples["val_extreme"],
            datasets=datasets,
        )
    val_scores = evaluate_predictions(
        predictions=val_predictions,
        labels=val_y,
        dataset_ids=samples["val_dataset"],
        extreme_mask=samples["val_extreme"],
        datasets=datasets,
    )
    regime_stats: dict[str, float] = {}
    train_regime_scores: dict[str, Any] | None = None
    val_regime_scores: dict[str, Any] | None = None
    if args.use_regime:
        train_regime_predictions, train_high_regime = apply_regime_postprocess(
            predictions=train_predictions,
            features=train_x,
            dataset_ids=samples["train_dataset"],
            regime_config=regime_config,
            low_regime_action=args.low_regime_action,
        )
        val_regime_predictions, val_high_regime = apply_regime_postprocess(
            predictions=val_predictions,
            features=val_x,
            dataset_ids=samples["val_dataset"],
            regime_config=regime_config,
            low_regime_action=args.low_regime_action,
        )
        train_regime_scores = evaluate_predictions(
            predictions=train_regime_predictions,
            labels=train_y,
            dataset_ids=samples["train_dataset"],
            extreme_mask=samples["train_extreme"],
            datasets=datasets,
        )
        val_regime_scores = evaluate_predictions(
            predictions=val_regime_predictions,
            labels=val_y,
            dataset_ids=samples["val_dataset"],
            extreme_mask=samples["val_extreme"],
            datasets=datasets,
        )

        regime_stats = {
            "sampled_train_high_regime_rate": float(np.mean(train_high_regime)),
            "validation_high_regime_rate": float(np.mean(val_high_regime)),
            "sampled_train_high_regime_extreme_rate": float(np.mean(train_high_regime[samples["train_extreme"]]))
            if np.any(samples["train_extreme"])
            else float("nan"),
            "validation_high_regime_extreme_rate": float(np.mean(val_high_regime[samples["val_extreme"]]))
            if np.any(samples["val_extreme"])
            else float("nan"),
        }

    metadata = {
        "seed": args.seed,
        "datasets": datasets,
        "feature_count": int(train_x.shape[1]),
        "original_feature_count": int(samples["original_feature_count"][0]),
        "feature_selection": {
            key: value
            for key, value in feature_selection.items()
            if key != "selected_indices"
        },
        "train_rows": int(train_x.shape[0]),
        "validation_rows": int(val_x.shape[0]),
        "model_files": model_files,
        "params": params,
        "eval_metric": args.eval_metric,
        "extreme_weight": args.extreme_weight,
        "use_residual_reweight": args.use_residual_reweight,
        "residual_weighting": residual_weight_metadata,
        "stage1_ensemble_weight": args.stage1_ensemble_weight if args.use_residual_reweight else 1.0,
        "target_transform": {
            "method": args.target_transform,
            "per_dataset": samples["target_transform"],
        },
        "use_regime": args.use_regime,
        "regime_config": regime_config,
        "regime_stats": regime_stats,
        "low_regime_action": args.low_regime_action,
        "scores": {
            "sampled_train_stage1_raw": stage1_train_scores,
            "validation_stage1_raw": stage1_val_scores,
            "sampled_train_raw": train_scores,
            "validation_raw": val_scores,
        },
    }
    if args.use_residual_reweight:
        metadata["scores"]["sampled_train_stage2_raw"] = stage2_train_scores
        metadata["scores"]["validation_stage2_raw"] = stage2_val_scores
        ensemble_config = {
            "type": "weighted_average",
            "stage1_weight": args.stage1_ensemble_weight,
            "stage2_weight": 1.0 - args.stage1_ensemble_weight,
            "targets": {
                target_name: {
                    "stage1_model": model_files[target_name]["stage1"],
                    "stage2_model": model_files[target_name]["stage2"],
                }
                for target_name in TARGETS
            },
        }
        ensemble_path = models_dir / "ensemble_config.json"
        ensemble_path.write_text(json.dumps(ensemble_config, ensure_ascii=False, indent=2), encoding="utf-8")
        metadata["ensemble_config_file"] = str(ensemble_path)
    if args.use_regime:
        metadata["scores"]["sampled_train_regime"] = train_regime_scores
        metadata["scores"]["validation_regime"] = val_regime_scores
    metadata_path = models_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[sampled_train_stage1_raw_scores]", json.dumps(stage1_train_scores["summary"], ensure_ascii=False, indent=2), flush=True)
    print("[validation_stage1_raw_scores]", json.dumps(stage1_val_scores["summary"], ensure_ascii=False, indent=2), flush=True)
    if args.use_residual_reweight:
        print(
            "[sampled_train_stage2_raw_scores]",
            json.dumps(stage2_train_scores["summary"], ensure_ascii=False, indent=2),
            flush=True,
        )
        print(
            "[validation_stage2_raw_scores]",
            json.dumps(stage2_val_scores["summary"], ensure_ascii=False, indent=2),
            flush=True,
        )
    print("[sampled_train_raw_scores]", json.dumps(train_scores["summary"], ensure_ascii=False, indent=2), flush=True)
    print("[validation_raw_scores]", json.dumps(val_scores["summary"], ensure_ascii=False, indent=2), flush=True)
    if args.use_regime:
        regime_path = models_dir / "regime_config.json"
        regime_path.write_text(json.dumps(regime_config, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            "[sampled_train_regime_scores]",
            json.dumps(train_regime_scores["summary"], ensure_ascii=False, indent=2),
            flush=True,
        )
        print(
            "[validation_regime_scores]",
            json.dumps(val_regime_scores["summary"], ensure_ascii=False, indent=2),
            flush=True,
        )
        print("[regime_stats]", json.dumps(regime_stats, ensure_ascii=False, indent=2), flush=True)
        print(f"[save] regime config: {regime_path}", flush=True)
    if args.use_residual_reweight:
        print(f"[save] ensemble config: {ensemble_path}", flush=True)
    print(f"[save] metadata: {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
