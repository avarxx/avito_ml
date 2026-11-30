import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", default="sentiment_reviews.ipynb")
    parser.add_argument("--output", default="sentiment_reviews.executed.ipynb")
    parser.add_argument("--through-cell", type=int, default=None,
                        help="Только для технической проверки: индекс последней ячейки, с нуля")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    for variable, subdir in [("HF_HOME", "huggingface"), ("MPLCONFIGDIR", "matplotlib"),
                              ("JUPYTER_RUNTIME_DIR", "jupyter")]:
        os.environ.setdefault(variable, str(root / ".cache" / subdir))
    notebook = nbformat.read(root / args.notebook, as_version=4)
    client = NotebookClient(notebook, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(root)}})
    try:
        with client.setup_kernel():
            for i, cell in enumerate(notebook.cells):
                if args.through_cell is not None and i > args.through_cell:
                    break
                print(f"Cell {i + 1}/{len(notebook.cells)}: {cell.cell_type}", flush=True)
                client.execute_cell(cell, i)
                nbformat.write(notebook, root / args.output)
    finally:
        nbformat.write(notebook, root / args.output)
    print(f"Saved: {root / args.output}", flush=True)


if __name__ == "__main__":
    main()
