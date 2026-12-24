#!/usr/bin/env python3
"""Make the README pictures: real engram output on a tiny made-up shop.

    python3 tools/pictures.py SHOP_FOLDER      # needs rich and playwright with Chromium
"""
import io
import os
from pathlib import Path
import re
import subprocess
import sys

from playwright.sync_api import sync_playwright
from rich.console import Console
from rich.terminal_theme import TerminalTheme
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]
SHOP = Path(sys.argv[1]).resolve()
OUT = ROOT / "docs/images"
THEME = TerminalTheme((40, 42, 54), (248, 248, 242),
                      [(33, 34, 44), (255, 85, 85), (80, 250, 123), (241, 250, 140), (189, 147, 249), (255, 121, 198), (139, 233, 253), (248, 248, 242)],
                      [(130, 140, 180), (255, 110, 110), (105, 255, 148), (255, 255, 165), (214, 172, 255), (255, 146, 223), (164, 255, 255), (255, 255, 255)])


def engram(*args):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-m", "engram", *args], cwd=SHOP, env=env, capture_output=True, text=True).stdout
    return "\n".join(l for l in out.split("\n") if not l.startswith("[map ")).strip("\n")


def picture(name, *commands, width=92, last=None):
    console = Console(width=width, record=True, file=io.StringIO(), force_terminal=True, color_system="truecolor")
    for command in commands:
        console.print(Text("$ ", "bold green") + Text("engram " + " ".join(f'"{a}"' if " " in a else a for a in command), "bold"))
        text = engram(*command)
        text = text[:text.index(last)].rstrip() if last and last in text else text
        for line in text.split("\n"):
            row = Text(line)
            row.highlight_regex(r"[\w/]+\.py(::\w+)?(:\d+(-\d+)?)?", "cyan")
            row.highlight_regex(r"--\w+( \[[^\]]*\])?-->?|<--\w+( \[[^\]]*\])?--", "bright_black")
            row.highlight_regex(r"^(IMPACT|NODE|depth \d|blast radius|call path|---).*", "bold yellow" if not line.startswith("---") else "bright_black")
            console.print(row)
        console.print()
    svg = console.export_svg(title="engram", theme=THEME, unique_id=name)
    w, h = (round(float(x)) for x in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())
    page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1.5)
    page.set_content("<style>body{margin:0;background:transparent}svg{display:block}</style>" + svg)
    page.wait_for_timeout(500)
    page.screenshot(path=str(OUT / f"{name}.png"), omit_background=True)


OUT.mkdir(parents=True, exist_ok=True)
engram("build", ".")
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    picture("impact", ("impact", "best_discount"), last="may be incomplete")
    picture("path", ("path", "post_order", "best_discount"), ("explain", "total"))
    subprocess.run([sys.executable, "-m", "engram", "build", "engram"], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True)
    subprocess.run([sys.executable, "-m", "engram", "viz"], cwd=ROOT / "engram", env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True)
    page = browser.new_page(viewport={"width": 1100, "height": 640}, device_scale_factor=1.5)
    page.goto(f"file://{ROOT}/engram/.engram/graph.html")
    page.wait_for_timeout(3500)
    page.screenshot(path=str(OUT / "graph.png"))
