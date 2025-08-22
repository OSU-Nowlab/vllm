import argparse
import re
from collections import defaultdict
from typing import Dict, Tuple
from openpyxl import Workbook
from openpyxl.utils import get_column_letter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse flash_attn_varlen benchmark log and export CSV."
    )
    parser.add_argument(
        "--log",
        required=True,
        help="Path to the benchmark stdout log to parse.",
    )
    parser.add_argument(
        "--out",
        default="fa_varlen_bench.xlsx",
        help="Output XLSX file path.",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=16,
        help="Block size (page size) used during the benchmark. Defaults to 16.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
        help="Max sequence length used during the benchmark. Defaults to 2048.",
    )
    parser.add_argument(
        "--include-without",
        action="store_true",
        help="Include 'w/o cuda graph' column in the CSV. By default only 'with cuda graph' is exported.",
    )
    return parser.parse_args()


def parse_log(
    log_text: str,
    page_size: int,
    max_model_len: int,
) -> Dict[Tuple[int, int, int, int, int], Dict[str, float]]:
    pattern = re.compile(
        r"^\s*(?P<desc>(?:with|w/o) cuda graph) \[seqs=(?P<bs>\d+), len=(?P<seqlen>\d+), window=\((?P<sw1>-?\d+),\s*(?P<sw2>-?\d+)\)\]: median=(?P<median>[0-9]*\.?[0-9]+)ms\s*$"
    )

    # Map: (BS, seq_len, block_size, max_model_len, sw_size) -> {"with": ms, "w/o": ms}
    rows: Dict[Tuple[int, int, int, int, int], Dict[str, float]] = defaultdict(dict)

    for line in log_text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        desc = match.group("desc")
        bs = int(match.group("bs"))
        seq_len = int(match.group("seqlen"))
        sw1 = int(match.group("sw1"))
        # sw2 is unused for the summary; treat (-1, -1) as 0 per request
        sw_size = 0 if sw1 < 0 else sw1
        median_ms = float(match.group("median"))

        key = (bs, seq_len, page_size, max_model_len, sw_size)
        if desc.startswith("with"):
            rows[key]["with_cuda_graph_ms"] = median_ms
        else:
            rows[key]["without_cuda_graph_ms"] = median_ms

    return rows


def write_xlsx(
    rows: Dict[Tuple[int, int, int, int, int], Dict[str, float]], out_path: str, include_without: bool
) -> None:
    # Columns ordered as requested: BS, seq len, block size, max_seq_len, SW size
    if include_without:
        headers = [
            "BS",
            "seq len",
            "block size",
            "max_seq_len",
            "SW size",
            "w/o cuda graph (ms)",
            "with cuda graph (ms)",
        ]
    else:
        headers = [
            "BS",
            "seq len",
            "block size",
            "max_seq_len",
            "SW size",
            "time (ms)",
        ]

    # Keep only keys that have with-cuda-graph measurements
    filtered = {k: v for k, v in rows.items() if "with_cuda_graph_ms" in v}
    wb = Workbook()
    ws = wb.active
    ws.title = "fa_varlen_bench"
    ws.append(headers)

    # Group by seq len first, then by SW size. Insert blank row after each SW group.
    seq_lens = sorted({k[1] for k in filtered.keys()})
    for seq_len_val in seq_lens:
        sw_sizes = sorted({k[4] for k in filtered.keys() if k[1] == seq_len_val})
        for sw in sw_sizes:
            group_keys = [k for k in filtered.keys() if k[1] == seq_len_val and k[4] == sw]
            group_keys.sort(key=lambda k: k[0])  # sort by BS asc
            for (bs, seq_len, block_size, max_seq_len, sw_size) in group_keys:
                metrics = filtered[(bs, seq_len, block_size, max_seq_len, sw_size)]
                without_val = metrics.get("without_cuda_graph_ms")
                with_val = metrics.get("with_cuda_graph_ms")
                if include_without:
                    row = [
                        bs,
                        seq_len,
                        block_size,
                        max_seq_len,
                        sw_size,
                        without_val if without_val is not None else None,
                        with_val if with_val is not None else None,
                    ]
                else:
                    row = [
                        bs,
                        seq_len,
                        block_size,
                        max_seq_len,
                        sw_size,
                        with_val if with_val is not None else None,
                    ]
                ws.append(row)
            # blank row after each SW group
            ws.append([None] * len(headers))

    # Auto-fit basic column widths
    for idx, header in enumerate(headers, start=1):
        col_letter = get_column_letter(idx)
        ws.column_dimensions[col_letter].width = max(12, len(header) + 2)

    wb.save(out_path)


def main() -> None:
    args = parse_args()
    with open(args.log, "r") as f:
        text = f.read()
    rows = parse_log(text, args.page_size, args.max_model_len)
    write_xlsx(rows, args.out, args.include_without)


if __name__ == "__main__":
    main()


