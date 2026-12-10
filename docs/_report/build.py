"""Rebuild docs/paper.html from paper.tpl.html and the figures in figs.py.
   python3 docs/_report/build.py          (from the repository root)
The PDF is printed from the built page with a browser's print-to-PDF (Letter, margins 16/15/18 mm).
Jekyll ignores this folder (leading underscore)."""
import os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import figs
s = open(os.path.join(here, "paper.tpl.html")).read()
F = {"FIG1": figs.fig_overview(), "FIG2": figs.fig_layout(), "FIG3": figs.fig_replay(),
     "FIG4": figs.fig_split(), "FIG5": figs.fig_where(), "FIG6": figs.fig_margins(), "FIG7": figs.fig_transport(), "FIG8": figs.fig_layer_grid()}
for k, v in F.items(): s = s.replace("{{%s}}" % k, v)
s = re.sub(r"\{\{c(\d+)\}\}", lambda m: f'<a class="cite" href="#r{m.group(1)}">[{m.group(1)}]</a>', s)
assert "{{" not in s, re.findall(r"\{\{\w+\}\}", s)
out = os.path.join(here, "..", "paper.html")
open(out, "w").write(s)
print(f"wrote {os.path.normpath(out)} ({len(s)} bytes)")
