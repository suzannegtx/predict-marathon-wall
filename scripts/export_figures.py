"""Exports every figure of notebooks 00, 01 and 02 (and the versioned PNGs of outputs/figures/) as PNG for the
visual review before publication (docs/MAINTAINING.md,
"Before publishing"; DATA_CARD, "Limits of the automated privacy check").

Reads the saved outputs of the executed notebooks (nothing is re-run) and writes
outputs/figures_review/<notebook>_cell<NN>_<k>.png (gitignored, not versioned), plus an index.csv listing each
figure with its cell and the first line of the preceding Markdown cell, to help the review.

Usage (from the repository root, after building the notebooks with --execute):
    python scripts/export_figures.py
"""
import base64
import csv
import sys
from pathlib import Path

import nbformat

root = Path(__file__).resolve().parents[1]
out = root / "outputs" / "figures_review"
NOTEBOOKS = ["00_feasibility", "01_validation", "02_results"]


def main() -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in NOTEBOOKS:
        nb = nbformat.read(root / "notebooks" / f"{name}.ipynb", as_version=4)
        context = ""
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "markdown":
                context = next((ln.strip("#> *") for ln in cell.source.splitlines() if ln.strip()), "")
                continue
            k = 0
            for o in cell.get("outputs", []):
                png = o.get("data", {}).get("image/png")
                if png:
                    k += 1
                    f = out / f"{name}_cell{i:02d}_{k}.png"
                    f.write_bytes(base64.b64decode(png))
                    rows.append(dict(file=f.name, notebook=name, cell=i, context=context[:120]))
    for p in sorted((root / "outputs" / "figures").glob("*.png")):     # versioned figures, reviewed as well
        f = out / f"outputs_figures_{p.name}"
        f.write_bytes(p.read_bytes())
        rows.append(dict(file=f.name, notebook="outputs/figures", cell="", context=p.name))
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "notebook", "cell", "context"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} figures written to {out.relative_to(root)}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
