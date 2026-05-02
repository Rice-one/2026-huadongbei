from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from factor import generate_factors


TARGETS = ("Ret5", "Ret60")
DATASET_GROUP_ALIASES = {
    "unknown": tuple(f"dataset{i}" for i in range(0, 6)),
    "crypto": tuple(f"dataset{i}" for i in range(6, 20)),
    "virtual": tuple(f"dataset{i}" for i in range(6, 20)),
    "star": tuple(f"dataset{i}" for i in range(20, 30)),
    "all": tuple(f"dataset{i}" for i in range(30)),
}


def feature_names() -> list[str]:
    names = [
        "dataset_id",
        "log_open",
        "log_high",
        "log_low",
        "log_close",
        "log_volume",
        "close_open_ret",
        "high_open_ret",
        "low_open_ret",
        "high_low_range",
        "close_location",
        "body_to_range",
        "upper_wick_to_range",
        "lower_wick_to_range",
        "one_bar_ret",
        "abs_one_bar_ret",
    ]
    for window in (1, 2, 3, 5, 10, 20, 30, 60, 120, 240, 480, 1440):
        names.append(f"momentum_{window}")
        names.append(f"momentum_z_{window}")
    for window in (5, 10, 20, 30, 60, 120, 240, 480, 1440):
        names.extend(
            [
                f"ret_mean_{window}",
                f"ret_std_{window}",
                f"abs_ret_mean_{window}",
                f"range_mean_{window}",
                f"price_deviation_{window}",
                f"volume_deviation_{window}",
                f"volume_z_{window}",
                f"range_relative_{window}",
            ]
        )
    return names


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_datasets(value: str, all_datasets: list[str]) -> list[str]:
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
        elif item.startswith("dataset"):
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
    if denom == 0.0:
        return float("nan")
    return float((pred * label).sum() / denom)


def fill_and_standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64, copy=False)
    finite = np.isfinite(x64)
    finite_rate = finite.mean(axis=0)

    filled = x64.copy()
    col_mean = np.zeros(x64.shape[1], dtype=np.float64)
    for col in range(x64.shape[1]):
        valid = finite[:, col]
        if np.any(valid):
            mean = float(np.mean(x64[valid, col]))
        else:
            mean = 0.0
        col_mean[col] = mean
        filled[~valid, col] = mean

    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    standardized = filled - mean
    nonconstant = std > 1e-12
    standardized[:, nonconstant] /= std[nonconstant]
    standardized[:, ~nonconstant] = 0.0
    return standardized.astype(np.float32), finite_rate.astype(np.float32), std.astype(np.float32)


def collect_analysis_sample(
    config: dict[str, Any],
    data_dir: Path,
    datasets: list[str],
    rng: np.random.Generator,
    val_fraction: float,
    gap: int,
    max_normal_per_dataset: int,
    max_extreme_per_dataset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    extreme_parts: list[np.ndarray] = []
    dataset_parts: list[np.ndarray] = []

    for dataset in datasets:
        ohlcv, intervals = load_arrays(config, data_dir, dataset)
        n = int(ohlcv.shape[0])
        val_start = int(n * (1.0 - val_fraction))
        train_end = max(0, val_start - gap)
        print(f"[data] {dataset}: rows={n}, train_end={train_end}", flush=True)

        labels = np.asarray(ohlcv[:, 6:8], dtype=np.float32)
        finite_labels = np.isfinite(labels).all(axis=1)
        index_values = np.asarray(ohlcv[:, 0], dtype=np.int64)
        extreme = build_extreme_mask(index_values, intervals)
        row_ids = np.arange(n)
        train_base = (row_ids < train_end) & finite_labels

        normal_idx = sample_indices(train_base & ~extreme, max_normal_per_dataset, rng)
        extreme_idx = sample_indices(train_base & extreme, max_extreme_per_dataset, rng)
        sample_idx = np.sort(np.concatenate([normal_idx, extreme_idx]))
        if len(sample_idx) == 0:
            raise RuntimeError(f"{dataset} produced no analysis rows")

        inputs = np.asarray(ohlcv[:, 1:6], dtype=np.float32)
        factors = generate_factors(dataset, inputs)

        x_parts.append(np.asarray(factors[sample_idx], dtype=np.float32))
        y_parts.append(labels[sample_idx])
        extreme_parts.append(extreme[sample_idx])
        dataset_parts.append(np.full(len(sample_idx), dataset, dtype=object))
        print(
            f"[sample] {dataset}: total={len(sample_idx)}, normal={len(normal_idx)}, extreme={len(extreme_idx)}",
            flush=True,
        )

    return (
        np.concatenate(x_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(extreme_parts, axis=0),
        np.concatenate(dataset_parts, axis=0),
    )


def compute_factor_ic(
    x_filled: np.ndarray,
    labels: np.ndarray,
    extreme: np.ndarray,
    names: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    subset_masks = {
        "all": np.ones(labels.shape[0], dtype=bool),
        "normal": ~extreme,
        "extreme": extreme,
    }
    for idx, name in enumerate(names):
        row: dict[str, Any] = {"feature_index": idx, "feature_name": name}
        abs_values: list[float] = []
        for subset_name, subset_mask in subset_masks.items():
            for target_idx, target_name in enumerate(TARGETS):
                value = pearson_ic(x_filled[subset_mask, idx], labels[subset_mask, target_idx])
                row[f"ic_{subset_name}_{target_name}"] = value
                if subset_name != "all" and np.isfinite(value):
                    abs_values.append(abs(value))
        row["mean_abs_group_ic"] = float(np.mean(abs_values)) if abs_values else float("nan")
        row["max_abs_group_ic"] = float(np.max(abs_values)) if abs_values else float("nan")
        rows.append(row)
    return rows


def greedy_select_by_corr(
    corr: np.ndarray,
    priority: np.ndarray,
    eligible: np.ndarray,
    threshold: float,
) -> tuple[list[int], list[dict[str, Any]]]:
    order = np.argsort(-priority)
    selected: list[int] = []
    dropped: list[dict[str, Any]] = []

    for idx in order:
        idx = int(idx)
        if not eligible[idx]:
            dropped.append({"feature_index": idx, "reason": "ineligible"})
            continue
        if not np.isfinite(priority[idx]):
            dropped.append({"feature_index": idx, "reason": "nonfinite_priority"})
            continue

        blocker = None
        blocker_corr = 0.0
        if selected:
            selected_corr = np.abs(corr[idx, selected])
            max_pos = int(np.argmax(selected_corr))
            blocker_corr = float(selected_corr[max_pos])
            if blocker_corr >= threshold:
                blocker = selected[max_pos]

        if blocker is None:
            selected.append(idx)
        else:
            dropped.append(
                {
                    "feature_index": idx,
                    "reason": "high_correlation",
                    "blocked_by": int(blocker),
                    "abs_corr": blocker_corr,
                }
            )

    return selected, dropped


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select less redundant factors by correlation for a dataset group.")
    parser.add_argument("--config", default="c_dataset_config.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--datasets", default="crypto")
    parser.add_argument("--output-dir", default="factor_analysis_crypto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--gap", type=int, default=60)
    parser.add_argument("--max-normal-per-dataset", type=int, default=40000)
    parser.add_argument("--max-extreme-per-dataset", type=int, default=10000)
    parser.add_argument("--corr-threshold", type=float, default=0.90)
    parser.add_argument("--min-finite-rate", type=float, default=0.50)
    parser.add_argument("--priority-metric", choices=("mean_abs_group_ic", "max_abs_group_ic"), default="mean_abs_group_ic")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    data_dir = Path(args.data_dir or config["dataset_dir"])
    datasets = parse_datasets(args.datasets, config["dataset_names"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    names = feature_names()
    x, labels, extreme, dataset_ids = collect_analysis_sample(
        config=config,
        data_dir=data_dir,
        datasets=datasets,
        rng=rng,
        val_fraction=args.val_fraction,
        gap=args.gap,
        max_normal_per_dataset=args.max_normal_per_dataset,
        max_extreme_per_dataset=args.max_extreme_per_dataset,
    )
    if x.shape[1] != len(names):
        names = [f"feature_{idx}" for idx in range(x.shape[1])]

    print(f"[matrix] rows={x.shape[0]}, features={x.shape[1]}", flush=True)
    x_filled, finite_rate, std = fill_and_standardize(x)
    corr = np.corrcoef(x_filled, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    ic_rows = compute_factor_ic(x_filled, labels, extreme, names)
    for row in ic_rows:
        idx = int(row["feature_index"])
        row["finite_rate"] = float(finite_rate[idx])
        row["std"] = float(std[idx])

    priority = np.asarray([row[args.priority_metric] for row in ic_rows], dtype=np.float64)
    eligible = (finite_rate >= args.min_finite_rate) & (std > 1e-12)
    selected, dropped = greedy_select_by_corr(
        corr=corr,
        priority=priority,
        eligible=eligible,
        threshold=args.corr_threshold,
    )
    selected_set = set(selected)
    dropped_indices = [int(row["feature_index"]) for row in dropped]

    for row in ic_rows:
        idx = int(row["feature_index"])
        row["selected"] = idx in selected_set
        row["priority"] = float(priority[idx]) if np.isfinite(priority[idx]) else float("nan")

    high_corr_rows: list[dict[str, Any]] = []
    for i in range(corr.shape[0]):
        for j in range(i + 1, corr.shape[1]):
            value = float(corr[i, j])
            if abs(value) >= args.corr_threshold:
                high_corr_rows.append(
                    {
                        "feature_i": i,
                        "name_i": names[i],
                        "feature_j": j,
                        "name_j": names[j],
                        "corr": value,
                        "abs_corr": abs(value),
                        "selected_i": i in selected_set,
                        "selected_j": j in selected_set,
                    }
                )
    high_corr_rows.sort(key=lambda row: row["abs_corr"], reverse=True)

    ic_fields = [
        "feature_index",
        "feature_name",
        "selected",
        "priority",
        "finite_rate",
        "std",
        "mean_abs_group_ic",
        "max_abs_group_ic",
        "ic_all_Ret5",
        "ic_all_Ret60",
        "ic_normal_Ret5",
        "ic_normal_Ret60",
        "ic_extreme_Ret5",
        "ic_extreme_Ret60",
    ]
    write_csv(output_dir / "factor_ic_summary.csv", ic_rows, ic_fields)
    write_csv(
        output_dir / "high_corr_pairs.csv",
        high_corr_rows,
        ["feature_i", "name_i", "feature_j", "name_j", "corr", "abs_corr", "selected_i", "selected_j"],
    )

    drop_rows: list[dict[str, Any]] = []
    for row in dropped:
        idx = int(row["feature_index"])
        out = {
            "feature_index": idx,
            "feature_name": names[idx],
            "reason": row["reason"],
            "priority": float(priority[idx]) if np.isfinite(priority[idx]) else float("nan"),
        }
        if "blocked_by" in row:
            blocker = int(row["blocked_by"])
            out["blocked_by"] = blocker
            out["blocked_by_name"] = names[blocker]
            out["abs_corr"] = row["abs_corr"]
        drop_rows.append(out)
    write_csv(
        output_dir / "dropped_features.csv",
        drop_rows,
        ["feature_index", "feature_name", "reason", "priority", "blocked_by", "blocked_by_name", "abs_corr"],
    )

    selection = {
        "method": "correlation_greedy_by_ic_priority",
        "datasets": datasets,
        "sample_rows": int(x.shape[0]),
        "feature_count": int(x.shape[1]),
        "selected_count": int(len(selected)),
        "dropped_count": int(len(dropped_indices)),
        "corr_threshold": args.corr_threshold,
        "min_finite_rate": args.min_finite_rate,
        "priority_metric": args.priority_metric,
        "selected_indices": selected,
        "selected_names": [names[idx] for idx in selected],
        "dropped_indices": dropped_indices,
        "dropped_names": [names[idx] for idx in dropped_indices],
        "outputs": {
            "factor_ic_summary": str(output_dir / "factor_ic_summary.csv"),
            "high_corr_pairs": str(output_dir / "high_corr_pairs.csv"),
            "dropped_features": str(output_dir / "dropped_features.csv"),
        },
    }
    selection_path = output_dir / "feature_selection_corr.json"
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[save] selected={len(selected)} / {x.shape[1]}, dropped={len(dropped_indices)}, "
        f"selection={selection_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
