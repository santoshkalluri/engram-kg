#!/usr/bin/env python3
"""Draw docs/images/architecture.svg and .png (the PNG step needs playwright with Chromium)."""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs/images"
ORANGE, CYAN, GREEN, VIOLET, GREY, TEXT = "#FFB86C", "#8BE9FD", "#50FA7B", "#BD93F9", "#9AA0B8", "#F8F8F2"
parts = []


def text(x, y, words, size=15, colour=TEXT, weight=400, anchor="middle", mono=False):
    family = "'DejaVu Sans Mono',monospace" if mono else "'Noto Sans','DejaVu Sans',sans-serif"
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{colour}" font-weight="{weight}" '
                 f'text-anchor="{anchor}" font-family="{family}">{escape(words)}</text>')


def box(x, y, w, h, title, lines=(), files="", colour=VIOLET):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="#343746" stroke="{colour}" '
                 'stroke-width="2"/>')
    middle, row = x + w / 2, y + 32
    text(middle, row, title, 19, colour, 700)
    for line in lines:
        row += 24
        text(middle, row, line, 15)
    if files:
        text(middle, y + h - 14, files, 12.5, GREY, mono=True)


def arrow(points, colour=GREY, both=False, dashed=False):
    path = "M" + " L".join(f"{x},{y}" for x, y in points)
    name = colour.strip("#")
    parts.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2.5" stroke-linejoin="round" '
                 f'marker-end="url(#a{name})"' + (f' marker-start="url(#a{name})"' if both else "")
                 + (' stroke-dasharray="7 6"' if dashed else "") + "/>")


#BODY
box(330, 22, 540, 92, "Your project", ("code, documents and git history",), "", TEXT)
parts.append('<rect x="40" y="150" width="1120" height="420" rx="18" fill="#21222C" stroke="#6272A4" stroke-width="2"/>')
text(64, 180, "engram", 20, TEXT, 700, "start")
text(1136, 180, "runs on your computer", 14, GREY, 400, "end")
box(90, 212, 300, 116, "1. Read", ("finds functions, classes,", "tables and documents"), "extractors/", ORANGE)
box(450, 212, 300, 116, "2. Connect", ("who calls whom,", "and how sure that is"), "linker.py", ORANGE)
box(810, 212, 300, 116, "3. Remember", ("one small database", "in your project"), ".engram/engram.db", VIOLET)
box(90, 418, 300, 116, "Find", ("ranks the best passages", "for your question"), "retrieve.py", CYAN)
box(450, 418, 300, 116, "Trace", ("what breaks,", "who calls this"), "impact.py", CYAN)
box(810, 418, 300, 116, "Watch it run", ("adds calls that were", "really seen"), "engram observe", GREEN)
box(200, 632, 340, 92, "You", ("in the terminal, or as a picture",), "", TEXT)
box(660, 632, 340, 92, "Your AI agent", ("Claude Code, Codex, any MCP client",), "", TEXT)
arrow([(430, 116), (260, 206)], ORANGE)
arrow([(392, 270), (444, 270)], ORANGE)
arrow([(752, 270), (804, 270)], ORANGE)
arrow([(860, 330), (860, 372), (240, 372), (240, 412)], CYAN)
arrow([(600, 372), (600, 412)], CYAN)
arrow([(1010, 416), (1010, 334)], GREEN)
arrow([(270, 536), (340, 626)], CYAN, both=True)
arrow([(560, 536), (450, 626)], CYAN, both=True)
arrow([(660, 536), (780, 626)], CYAN, both=True)

markers = "".join(f'<marker id="a{c.strip("#")}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
                  f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                  for c in (ORANGE, CYAN, GREEN, GREY))
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 748" width="1200" height="748">'
       f'<title>How engram works</title><defs>{markers}</defs>'
       f'<rect width="1200" height="748" rx="18" fill="#282A36"/>{"".join(parts)}</svg>\n')
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "architecture.svg").write_text(svg)
from playwright.sync_api import sync_playwright  # noqa: E402
with sync_playwright() as pw:
    page = pw.chromium.launch().new_page(viewport={"width": 1200, "height": 748}, device_scale_factor=1.6)
    page.set_content("<style>body{margin:0;background:transparent}svg{display:block}</style>" + svg)
    page.screenshot(path=str(OUT / "architecture.png"), omit_background=True)
