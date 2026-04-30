from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


CONFIG_PATH = Path(__file__).with_name("c_dataset_config.json")
COLUMNS = ["index", "open", "high", "low", "close", "volume", "Ret5", "Ret60"]


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_dataset_name(value: str) -> str:
    value = value.strip()
    if value.startswith("dataset"):
        return value
    return f"dataset{int(value)}"


def load_arrays(config: dict, dataset: str) -> tuple[np.ndarray, np.ndarray]:
    base = Path(config["dataset_dir"])
    ohlcv = np.load(base / config["ohlcv_file_template"].format(dataset=dataset), mmap_mode="r")
    intervals = np.load(base / config["extreme_file_template"].format(dataset=dataset), mmap_mode="r")
    return ohlcv, intervals


def resolve_window(
    ohlcv: np.ndarray,
    intervals: np.ndarray,
    start: int,
    rows: int | None,
    interval_id: int | None,
    pad: int,
) -> tuple[int, int]:
    if interval_id is not None:
        if interval_id < 0 or interval_id >= len(intervals):
            raise ValueError(f"--interval must be in [0, {len(intervals) - 1}]")
        left, right = map(int, intervals[interval_id])
        start = max(0, left - pad)
        end = min(ohlcv.shape[0], right + pad + 1)
        return start, end

    start = max(0, start)
    if rows is None:
        end = ohlcv.shape[0]
    else:
        end = min(ohlcv.shape[0], start + max(0, rows))
    if end <= start:
        raise ValueError(f"empty export window: start={start}, end={end}")
    return start, end


def extreme_labels(index_values: np.ndarray, intervals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    is_extreme = np.zeros(len(index_values), dtype=bool)
    interval_ids = np.full(len(index_values), -1, dtype=np.int64)
    if len(index_values) == 0 or len(intervals) == 0:
        return is_extreme, interval_ids

    min_index = int(index_values[0])
    max_index = int(index_values[-1])
    overlap = np.where((intervals[:, 1] >= min_index) & (intervals[:, 0] <= max_index))[0]
    for interval_id in overlap:
        left_index = int(intervals[interval_id, 0])
        right_index = int(intervals[interval_id, 1])
        left = np.searchsorted(index_values, left_index, side="left")
        right = np.searchsorted(index_values, right_index, side="right")
        if right > left:
            is_extreme[left:right] = True
            span_ids = interval_ids[left:right]
            span_ids[span_ids == -1] = interval_id
    return is_extreme, interval_ids


def output_name(dataset: str, start: int, end: int, suffix: str) -> str:
    return f"{dataset}_rows_{start}_{end - 1}.{suffix}"


def export_csv(dataset: str, ohlcv: np.ndarray, intervals: np.ndarray, start: int, end: int, outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / output_name(dataset, start, end, "csv")
    data = np.asarray(ohlcv[start:end])
    labels, ids = extreme_labels(data[:, 0].astype(np.int64), intervals)

    with outfile.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "row", *COLUMNS, "is_extreme", "extreme_interval_id"])
        for offset, values in enumerate(data):
            writer.writerow(
                [
                    dataset,
                    start + offset,
                    int(values[0]),
                    *[format(float(v), ".10g") for v in values[1:]],
                    int(labels[offset]),
                    int(ids[offset]),
                ]
            )
    return outfile


def export_html(dataset: str, csv_file: Path, outdir: Path) -> Path:
    html_file = outdir / csv_file.with_suffix(".html").name
    rows: list[list[str]] = []
    with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    def esc(text: object) -> str:
        return (
            str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    head_cells = "".join(f"<th>{esc(h)}</th>" for h in header)
    body_rows = []
    extreme_col = header.index("is_extreme")
    for row in rows:
        cls = " class=\"extreme\"" if row[extreme_col] == "1" else ""
        cells = "".join(f"<td>{esc(cell)}</td>" for cell in row)
        body_rows.append(f"<tr{cls}>{cells}</tr>")

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{esc(dataset)} table</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; margin: 24px; color: #172033; }}
    h1 {{ font-size: 20px; margin: 0 0 12px; }}
    .meta {{ color: #596579; margin-bottom: 16px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    th, td {{ border: 1px solid #d9dee8; padding: 6px 8px; text-align: right; white-space: nowrap; }}
    th {{ position: sticky; top: 0; background: #eef2f7; z-index: 1; }}
    td:first-child, th:first-child {{ text-align: left; }}
    tr.extreme td {{ background: #ffe8e8; }}
  </style>
</head>
<body>
  <h1>{esc(dataset)} 表格预览</h1>
  <div class="meta">红色行表示该 index 落在 extreme_intervals 的闭区间内。完整数据在同名 CSV 文件中。</div>
  <table>
    <thead><tr>{head_cells}</tr></thead>
    <tbody>
      {"".join(body_rows)}
    </tbody>
  </table>
</body>
</html>
"""
    html_file.write_text(html, encoding="utf-8")
    return html_file


def export_one(
    config: dict,
    dataset: str,
    start: int,
    rows: int | None,
    interval_id: int | None,
    pad: int,
    outdir: Path,
    html: bool,
) -> list[Path]:
    ohlcv, intervals = load_arrays(config, dataset)
    left, right = resolve_window(ohlcv, intervals, start, rows, interval_id, pad)
    csv_file = export_csv(dataset, ohlcv, intervals, left, right, outdir)
    outputs = [csv_file]
    if html:
        outputs.append(export_html(dataset, csv_file, outdir))
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export C problem .npy arrays to table-like CSV/HTML files.")
    parser.add_argument("--dataset", default="0", help="Dataset id, for example 0 or dataset0.")
    parser.add_argument("--start", type=int, default=0, help="Start row offset.")
    parser.add_argument("--rows", type=int, default=1000, help="Number of rows to export.")
    parser.add_argument("--all-rows", action="store_true", help="Export the whole selected dataset.")
    parser.add_argument("--all-head", action="store_true", help="Export the first --rows rows of all 30 datasets.")
    parser.add_argument("--interval", type=int, default=None, help="Export rows around this extreme interval id.")
    parser.add_argument("--pad", type=int, default=100, help="Rows before/after --interval.")
    parser.add_argument("--html", action="store_true", help="Also create a browser-friendly HTML table.")
    parser.add_argument("--outdir", default="tables", help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    outdir = Path(args.outdir)
    rows = None if args.all_rows else args.rows

    if args.all_head:
        datasets = config["dataset_names"]
        interval_id = None
        start = 0
    else:
        datasets = [normalize_dataset_name(args.dataset)]
        interval_id = args.interval
        start = args.start

    for dataset in datasets:
        outputs = export_one(config, dataset, start, rows, interval_id, args.pad, outdir, args.html)
        for path in outputs:
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
