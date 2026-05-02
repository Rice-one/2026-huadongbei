from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run correlation-based factor selection, then train LightGBM with selected factors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="c_dataset_config.json")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--datasets", default="crypto")
    parser.add_argument("--analysis-dir", default="factor_analysis_crypto_corr")
    parser.add_argument("--models-dir", default="models_crypto_corr_selected")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--gap", type=int, default=60)
    parser.add_argument("--max-normal-per-dataset", type=int, default=40000)
    parser.add_argument("--max-extreme-per-dataset", type=int, default=10000)
    parser.add_argument("--corr-threshold", type=float, default=0.90)
    parser.add_argument("--min-finite-rate", type=float, default=0.50)
    parser.add_argument(
        "--priority-metric",
        choices=("mean_abs_group_ic", "max_abs_group_ic"),
        default="mean_abs_group_ic",
    )
    parser.add_argument(
        "--skip-selection",
        action="store_true",
        help="Reuse existing feature_selection_corr.json in --analysis-dir and only run training.",
    )
    args, train_extra_args = parser.parse_known_args()
    return args, train_extra_args


def append_optional_path(cmd: list[str], flag: str, value: str | None) -> None:
    if value:
        cmd.extend([flag, value])


def main() -> None:
    args, train_extra_args = parse_args()
    if train_extra_args and train_extra_args[0] == "--":
        train_extra_args = train_extra_args[1:]
    analysis_dir = Path(args.analysis_dir)
    selection_path = analysis_dir / "feature_selection_corr.json"

    if not args.skip_selection:
        selection_cmd = [
            sys.executable,
            "-B",
            "select_factors_by_corr.py",
            "--config",
            args.config,
            "--datasets",
            args.datasets,
            "--output-dir",
            str(analysis_dir),
            "--seed",
            str(args.seed),
            "--val-fraction",
            str(args.val_fraction),
            "--gap",
            str(args.gap),
            "--max-normal-per-dataset",
            str(args.max_normal_per_dataset),
            "--max-extreme-per-dataset",
            str(args.max_extreme_per_dataset),
            "--corr-threshold",
            str(args.corr_threshold),
            "--min-finite-rate",
            str(args.min_finite_rate),
            "--priority-metric",
            args.priority_metric,
        ]
        append_optional_path(selection_cmd, "--data-dir", args.data_dir)
        print("[pipeline] factor selection:", " ".join(selection_cmd), flush=True)
        subprocess.check_call(selection_cmd)

    if not selection_path.exists():
        raise FileNotFoundError(f"missing feature selection file: {selection_path}")

    train_cmd = [
        sys.executable,
        "-B",
        "train_lgbm.py",
        "--config",
        args.config,
        "--datasets",
        args.datasets,
        "--models-dir",
        args.models_dir,
        "--seed",
        str(args.seed),
        "--val-fraction",
        str(args.val_fraction),
        "--gap",
        str(args.gap),
        "--max-normal-train-per-dataset",
        str(args.max_normal_per_dataset),
        "--max-extreme-train-per-dataset",
        str(args.max_extreme_per_dataset),
        "--feature-selection",
        str(selection_path),
    ]
    append_optional_path(train_cmd, "--data-dir", args.data_dir)
    train_cmd.extend(train_extra_args)

    print("[pipeline] train:", " ".join(train_cmd), flush=True)
    subprocess.check_call(train_cmd)


if __name__ == "__main__":
    main()
