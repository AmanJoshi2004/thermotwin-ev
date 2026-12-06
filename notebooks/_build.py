"""Helper that writes the notebooks from plain Python lists (keeps them easy to diff and edit).

    python notebooks/_build.py        # rewrites every notebooks/NN_*.ipynb from notebooks/src/NN_*.py

Each source file is a sequence of cells separated by lines starting with `# %%`.
A cell whose first line is `# %% [markdown]` is markdown (each line starts with `# `).
"""

from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent


def parse(path: Path) -> list:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif text.strip():
            cells.append(nbformat.v4.new_code_cell(text))

    for line in path.read_text().splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def main():
    for src in sorted((HERE / "src").glob("[0-9][0-9]_*.py")):
        nb = nbformat.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells = parse(src)
        out = HERE / (src.stem + ".ipynb")
        nbformat.write(nb, out)
        print(f"wrote {out.name}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
