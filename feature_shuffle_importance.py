from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from factor import generate_factors
from select_factors_by_corr import feature_names
from train_lgbm import (
    TARGETS,
    build_extreme_mask,
    evaluate_predictions,
    load_config,
    load_feature_selection,
    parse_datasets,
    sample_indices,
)


def load_arrays(config: dict[str, Any], data_dir: Path, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    ohlcv_file = data_dir / config["ohlcv_file_template"].format(dataset=dataset)
    intervals_file = data_dir / config["extreme_file_template"].format(dataset=dataset)
    if not ohlcv_file.exists():
        raise FileNotFoundError(f"missing ohlcv file: {ohlcv_file}")
    if not intervals_file.exists():
        raise FileNotFoundError(f"missing intervals file: {intervals_file}")
    return np.load(ohlcv_file, mmap_mode="r"), np.load(intervals_file, mmap_mode="r")


def collect_validation_sample(
    config: dict[str, Any],
    data_dir: Path,
    datasets: list[str],
    rng: np.random.Generator,
    val_fraction: float,
    max_val_per_dataset: int,
    selected_feature_indices: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    dataset_parts: list[np.ndarray] = []
    extreme_parts: list[np.ndarray] = []

    for dataset in datasets:
        ohlcv, intervals = load_arrays(config, data_dir, dataset)
        n = int(ohlcv.shape[0])
        val_start = int(n * (1.0 - val_fraction))
        labels = np.asarray(ohlcv[:, 6:8], dtype=np.float32)
        finite_labels = np.isfinite(labels).all(axis=1)
        row_ids = np.arange(n)
        val_base = (row_ids >= val_start) & finite_labels

        val_idx = sample_indices(val_base, max_val_per_dataset, rng)
        if len(val_idx) == 0:
            raise RuntimeError(f"{dataset} produced no validation rows")

        inputs = np.asarray(ohlcv[:, 1:6], dtype=np.float32)
        factors = generate_factors(dataset, inputs)
        if selected_feature_indices is not None:
            factors = factors[:, selected_feature_indices]

        index_values = np.asarray(ohlcv[:, 0], dtype=np.int64)
        extreme = build_extreme_mask(index_values, intervals)

        x_parts.append(np.asarray(factors[val_idx], dtype=np.float32))
        y_parts.append(labels[val_idx])
        dataset_parts.append(np.full(len(val_idx), dataset, dtype=object))
        extreme_parts.append(extreme[val_idx])
        print(f"[sample] {dataset}: val={len(val_idx)}", flush=True)

    return (
        np.concatenate(x_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(dataset_parts, axis=0),
        np.concatenate(extreme_parts, axis=0),
    )


def predict_models(models_dir: Path, x: np.ndarray) -> np.ndarray:
    predictions = np.zeros((x.shape[0], len(TARGETS)), dtype=np.float32)
    for target_idx, target_name in enumerate(TARGETS):
        model_path = models_dir / f"lgb_{target_name.lower()}.txt"
        if not model_path.exists():
            raise FileNotFoundError(f"missing model file: {model_path}")
        booster = lgb.Booster(model_file=str(model_path))
        predictions[:, target_idx] = booster.predict(x, num_iteration=booster.best_iteration).astype(np.float32)
    return predictions


def build_metric_row(
    feature_index: int,
    feature_name: str,
    baseline_summary: dict[str, float],
    shuffled_summary_mean: dict[str, float],
    shuffled_summary_std: dict[str, float],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "feature_index": feature_index,
        "feature_name": feature_name,
    }
    for key, baseline_value in baseline_summary.items():
        shuffled_value = shuffled_summary_mean.get(key, float("nan"))
        shuffled_std = shuffled_summary_std.get(key, float("nan"))
        row[f"baseline_{key}"] = baseline_value
        row[f"shuffled_{key}"] = shuffled_value
        row[f"shuffle_std_{key}"] = shuffled_std
        row[f"delta_{key}"] = baseline_value - shuffled_value

    delta_mean = row.get("delta_mean_ic", float("nan"))
    delta_normal_5 = row.get("delta_mean_normal_Ret5", float("nan"))
    delta_normal_60 = row.get("delta_mean_normal_Ret60", float("nan"))
    delta_extreme_5 = row.get("delta_mean_extreme_Ret5", float("nan"))
    delta_extreme_60 = row.get("delta_mean_extreme_Ret60", float("nan"))

    row["noise_flag"] = bool(np.isfinite(delta_mean) and delta_mean < -1e-4)
    row["weak_flag"] = bool(np.isfinite(delta_mean) and abs(delta_mean) <= 1e-4)
    row["normal_harm_flag"] = bool(
        np.nanmean([delta_normal_5, delta_normal_60]) < -1e-4
        and np.nanmean([delta_extreme_5, delta_extreme_60]) > 1e-4
    )
    row["normal_help_flag"] = bool(np.nanmean([delta_normal_5, delta_normal_60]) > 1e-4)
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Permutation feature shuffling importance on validation IC.")
    parser.add_argument("--config", default="c_dataset_config.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--datasets", default="crypto")
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--feature-selection", default=None)
    parser.add_argument("--output-dir", default="feature_shuffle_crypto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--max-val-per-dataset", type=int, default=60000)
    parser.add_argument("--shuffle-repeats", type=int, default=1)
    parser.add_argument("--max-features", type=int, default=0, help="Debug option. 0 means all features.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.shuffle_repeats <= 0:
        raise ValueError("--shuffle-repeats must be positive")

    config = load_config(Path(args.config))
    data_dir = Path(args.data_dir or config["dataset_dir"])
    datasets = parse_datasets(args.datasets, config["dataset_names"])
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    feature_selection = load_feature_selection(Path(args.feature_selection) if args.feature_selection else None)
    selected_indices = feature_selection["selected_indices"]
    full_names = feature_names()
    if selected_indices is not None:
        names = [full_names[int(idx)] if int(idx) < len(full_names) else f"feature_{idx}" for idx in selected_indices]
    else:
        names = full_names

    x, labels, dataset_ids, extreme_mask = collect_validation_sample(
        config=config,
        data_dir=data_dir,
        datasets=datasets,
        rng=rng,
        val_fraction=args.val_fraction,
        max_val_per_dataset=args.max_val_per_dataset,
        selected_feature_indices=selected_indices,
    )
    if len(names) != x.shape[1]:
        names = [f"feature_{idx}" for idx in range(x.shape[1])]

    print(f"[matrix] val_x={x.shape}, repeats={args.shuffle_repeats}", flush=True)
    baseline_predictions = predict_models(models_dir, x)
    baseline_scores = evaluate_predictions(
        predictions=baseline_predictions,
        labels=labels,
        dataset_ids=dataset_ids,
        extreme_mask=extreme_mask,
        datasets=datasets,
    )
    baseline_summary = baseline_scores["summary"]
    print("[baseline]", json.dumps(baseline_summary, ensure_ascii=False, indent=2), flush=True)

    feature_count = x.shape[1] if args.max_features <= 0 else min(args.max_features, x.shape[1])
    rows: list[dict[str, Any]] = []
    for feature_idx in range(feature_count):
        repeat_summaries: list[dict[str, float]] = []
        for _ in range(args.shuffle_repeats):
            shuffled_x = x.copy()
            shuffled_x[:, feature_idx] = rng.permutation(shuffled_x[:, feature_idx])
            shuffled_predictions = predict_models(models_dir, shuffled_x)
            shuffled_scores = evaluate_predictions(
                predictions=shuffled_predictions,
                labels=labels,
                dataset_ids=dataset_ids,
                extreme_mask=extreme_mask,
                datasets=datasets,
            )
            repeat_summaries.append(shuffled_scores["summary"])

        keys = baseline_summary.keys()
        mean_summary = {
            key: float(np.mean([summary[key] for summary in repeat_summaries]))
            for key in keys
        }
        std_summary = {
            key: float(np.std([summary[key] for summary in repeat_summaries]))
            for key in keys
        }
        row = build_metric_row(
            feature_index=feature_idx,
            feature_name=names[feature_idx],
            baseline_summary=baseline_summary,
            shuffled_summary_mean=mean_summary,
            shuffled_summary_std=std_summary,
        )
        rows.append(row)
        print(
            f"[shuffle] {feature_idx + 1}/{feature_count} {names[feature_idx]} "
            f"delta_mean_ic={row['delta_mean_ic']:.6g}",
            flush=True,
        )

    rows.sort(key=lambda row: row["delta_mean_ic"], reverse=True)
    csv_path = output_dir / "feature_shuffle_importance.csv"
    write_csv(csv_path, rows)

    report = {
        "datasets": datasets,
        "models_dir": str(models_dir),
        "feature_selection": {
            key: value
            for key, value in feature_selection.items()
            if key != "selected_indices"
        },
        "rows": int(x.shape[0]),
        "features_evaluated": int(feature_count),
        "shuffle_repeats": int(args.shuffle_repeats),
        "baseline_summary": baseline_summary,
        "output_csv": str(csv_path),
        "top_positive": rows[:20],
        "top_negative": rows[-20:],
    }
    report_path = output_dir / "feature_shuffle_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {csv_path}", flush=True)
    print(f"[save] {report_path}", flush=True)


if __name__ == "__main__":
    main()
