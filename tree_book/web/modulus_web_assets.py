"""
Sphinx extension (loaded through `sphinx.local_extensions` in _config.yml) that publishes
tree_book/web/modulus_app.html, the in-browser (Pyodide) experiments of
tree_book/interactive_modulus.ipynb, as _build/html/_static/modulus_app.html.

It runs after every HTML build, incremental ones included, and fills the page's empty
<script type="text/x-python" id="spanningtreemar2025.py"> element with the current text of
tree_book/spanningtreemar2025.py, unchanged. The published page then needs no other file of the
book, so it also works when the built book is opened from disk (file://), where browsers block
fetch() of local files.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # tree_book/web
PAGE = HERE / "modulus_app.html"
ALGORITHMS = HERE.parent / "spanningtreemar2025.py"
SLOT = '<script type="text/x-python" id="spanningtreemar2025.py" data-src="../spanningtreemar2025.py"></script>'
FILLED = '<script type="text/x-python" id="spanningtreemar2025.py">\n{source}</script>'


def publish(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    page = PAGE.read_text(encoding="utf-8")
    source = ALGORITHMS.read_text(encoding="utf-8")
    if page.count(SLOT) != 1:
        raise RuntimeError(f"{PAGE.name} must contain {SLOT} exactly once")
    if "</script" in source.lower() or "<!--" in source:
        raise RuntimeError(f"{ALGORITHMS.name} contains text that would end its <script> element early")
    out = Path(app.outdir) / "_static" / PAGE.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace(SLOT, FILLED.format(source=source)), encoding="utf-8", newline="\n")


def setup(app):
    app.connect("build-finished", publish)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
