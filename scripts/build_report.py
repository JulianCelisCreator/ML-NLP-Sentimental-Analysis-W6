"""Render report/workshop_6/group4_medical_final_report.md to PDF (Markdown -> HTML -> WeasyPrint).

    env -u VIRTUAL_ENV .venv/bin/python scripts/build_report.py
"""

from pathlib import Path

import markdown
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "workshop_6" / "group4_medical_final_report.md"
OUT = SRC.with_suffix(".pdf")

CSS = """
@page { size: A4; margin: 2.1cm 2cm 2.2cm 2cm;
        @bottom-center { content: counter(page); font-size: 9pt; color: #555; }
        @top-right { content: "Team 4 — Workshop 6: Medical Domain Adaptation"; font-size: 8pt; color: #777; } }
@page :first { @top-right { content: none; } @bottom-center { content: none; } }
body { font-family: "DejaVu Serif", "Liberation Serif", serif; font-size: 10.4pt; line-height: 1.42; color: #111;
       text-align: justify; hyphens: auto; }
h1, h2, h3 { font-family: "DejaVu Sans", "Liberation Sans", sans-serif; color: #1f3a5f; text-align: left; }
h2 { font-size: 15pt; margin-top: 1.4em; border-bottom: 1px solid #c8d3e0; padding-bottom: 3px; }
h3 { font-size: 12pt; margin-top: 1.1em; }
.title-page { page-break-after: always; text-align: center; padding-top: 5.5cm; }
.title-page h1.title { text-align: center; }
.title-page .title { font-size: 22pt; line-height: 1.25; margin: 1.2cm 0.5cm; border: none; }
.title-page .course { font-size: 11pt; color: #444; }
.title-page .authors { font-size: 11pt; margin: 0.25cm 0; }
table { border-collapse: collapse; width: 100%; margin: 0.8em 0 1em 0; font-size: 8.6pt; text-align: left;
        page-break-inside: avoid; }
th { background: #e8eef5; font-family: "DejaVu Sans", sans-serif; font-weight: bold; }
th, td { border: 1px solid #c3ccd6; padding: 3px 5px; vertical-align: top; }
tr:nth-child(even) td { background: #f7f9fb; }
img { display: block; max-width: 100%; max-height: 10.5cm; margin: 0.6em auto 0.2em auto; }
p:has(> img) { text-align: center; }
.caption { font-size: 8.8pt; color: #333; text-align: center; margin: 0 1cm 1em 1cm; font-style: italic; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.8pt; background: #f2f2f2; padding: 0 2px; }
ol li, ul li { margin-bottom: 0.2em; }
h2:last-of-type + ol { font-size: 9pt; }
.appendix { page-break-before: always; }
"""


def add_blank_lines_before_lists(text: str) -> str:
    """Python-Markdown needs a blank line between a paragraph and a following list; insert it."""
    import re
    item = re.compile(r"^\s*(?:[-*]|\d+\.)\s")
    out, prev = [], ""
    for line in text.split("\n"):
        if item.match(line) and prev.strip() and not item.match(prev) and not prev.startswith((" ", "|", "#")):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def main() -> None:
    text = add_blank_lines_before_lists(SRC.read_text())
    html = markdown.markdown(text, extensions=["tables", "md_in_html", "sane_lists"])
    # Turn the alt text of each figure into a visible caption below it.
    import re
    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>',
                  r'<p><img alt="\1" src="\2"></p><p class="caption">\1</p>', html)
    doc = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>"
    HTML(string=doc, base_url=str(SRC.parent)).write_pdf(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
