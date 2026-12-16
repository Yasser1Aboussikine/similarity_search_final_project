"""Render docs/REPORT.md to docs/REPORT.pdf (A4, print layout) with headless Chrome/Edge.

    pip install markdown
    python docs/build_report_pdf.py [--browser "C:/Program Files/Google/Chrome/Application/chrome.exe"]

Figures are referenced relative to docs/ (docs/figures/*.png, from `python -m experiments.report_figures`).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
CANDIDATES = [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "microsoft-edge",
]

CSS = """
@page { size: A4; margin: 13mm 14mm 13mm 14mm; }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 9.5pt; line-height: 1.33;
       color: #191919; }
h1 { font-size: 13pt; margin: 0 0 3pt 0; line-height: 1.2; }
h2 { font-size: 10pt; margin: 7pt 0 2pt 0; border-bottom: 0.6pt solid #bbb; padding-bottom: 1pt; break-after: avoid; }
p { margin: 2.5pt 0; text-align: justify; }
ul { margin: 1pt 0 2.5pt 0; padding-left: 13pt; }
li { margin: 0.4pt 0; text-align: justify; }
li > ul { margin: 0.5pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; margin: 3pt 0 4pt 0; }
th, td { border-bottom: 0.5pt solid #ccc; padding: 1.4pt 3pt; }
th { border-bottom: 0.9pt solid #666; text-align: left; }
td:nth-child(n+2), th:nth-child(n+2) { text-align: right; }
img { width: 100%; margin: 2pt 0 0 0; }
em { color: #333; }
code { font-family: Consolas, monospace; font-size: 7.8pt; }
"""


def normalise_lists(md: str) -> str:
    """Python-Markdown needs a blank line before a list and 4-space nesting; GitHub needs neither."""
    import re

    out: list[str] = []
    for line in md.splitlines():
        m = re.match(r"^( *)([-*]|\d+\.) ", line)
        if m:
            depth = len(m.group(1)) // 2
            line = "    " * depth + line.lstrip()
            prev = out[-1] if out else ""
            if prev.strip() and not re.match(r"^ *([-*]|\d+\.) ", prev):
                out.append("")
        out.append(line)
    return "\n".join(out)


def find_browser(explicit: str | None) -> str:
    for c in ([explicit] if explicit else []) + CANDIDATES:
        if c and (Path(c).exists() or shutil.which(c)):
            return c
    sys.exit("No Chrome/Edge found; pass --browser PATH.")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DOCS / "REPORT.md"))
    ap.add_argument("--out", default=str(DOCS / "REPORT.pdf"))
    ap.add_argument("--browser")
    ap.add_argument("--keep-html", action="store_true")
    a = ap.parse_args(argv)
    md = Path(a.src).read_text(encoding="utf-8")
    body = markdown.markdown(normalise_lists(md), extensions=["tables", "sane_lists"])
    html = DOCS / "_report_print.html"
    html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>",
                    encoding="utf-8")
    out = Path(a.out).resolve()
    subprocess.run([find_browser(a.browser), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", html.resolve().as_uri()], check=True, capture_output=True)
    if not a.keep_html:
        html.unlink()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
