"""Web version of Fig. 1 (python tools/fig1_web.py 1.15) for the GitHub README: same layout, larger type, high resolution (the paper figure is unchanged)."""
import re, sys, os
scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(HERE, 'fig1_cell.py')).read()
src = src.replace("    y_ = 0.203 - 0.0495 * i_", "    y_ = 0.192 - 0.0475 * i_").replace("    if i_ > 0: arrow(0.853, y_ + 0.0335, 0.853, y_ + 0.016)", "    if i_ > 0: arrow(0.853, y_ + 0.0318, 0.853, y_ + 0.0158)")
src = re.sub(r"fontsize=(\d+(?:\.\d+)?)", lambda m: f"fontsize={round(float(m.group(1)) * scale, 2)}", src)
out = os.environ.get('FIG1_WEB_OUT', 'docs/assets/fig1_overview.png')
src = re.sub(r"fig\.savefig\('fig1_safe\.pdf'\); fig\.savefig\('fig1_safe\.png', dpi=260\)", f"fig.savefig({out!r}, dpi=300, facecolor='white')", src)
chk = open(os.path.join(HERE, 'text_check.py')).read(); i = src.rfind(f"fig.savefig({out!r}"); i = src.rfind('\n', 0, i) + 1
exec(compile(src[:i] + chk + '\n' + src[i:], 'fig1_web', 'exec'))
