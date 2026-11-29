"""Text-layout checker: flags drawn text outside the figure / its panel and overlapping text boxes."""
def text_artists(fig):
    arts = list(fig.texts)
    for ax in fig.axes:
        if not ax.axison:
            arts += list(ax.texts)
            if ax.get_legend(): arts += list(ax.get_legend().get_texts())
            continue
        arts += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            arts += [lab for loc, lab in zip(axis.get_majorticklocs(), axis.get_majorticklabels()) if lo - 1e-9 <= loc <= hi + 1e-9]
        if ax.get_legend(): arts += list(ax.get_legend().get_texts())
    for lg in fig.legends: arts += list(lg.get_texts())
    return [a for a in arts if a.get_visible() and a.get_text().strip()]
def check(fig, panels=None, tol=0.002):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); B = []
    for a in text_artists(fig):
        bb = a.get_window_extent(r); (x0, y0), (x1, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1)); B.append((a.get_text()[:22], x0, y0, x1, y1))
    out = []
    for i, (n, x0, y0, x1, y1) in enumerate(B):
        if x0 < -tol or x1 > 1 + tol or y0 < -tol or y1 > 1 + tol: out.append(('OUTSIDE-FIG', n))
        for (px0, px1, py0, py1) in (panels or []):
            if px0 <= (x0 + x1) / 2 <= px1 and py0 <= (y0 + y1) / 2 <= py1 and (x0 < px0 - tol or x1 > px1 + tol or y0 < py0 - tol or y1 > py1 + tol):
                out.append(('OUTSIDE-PANEL', n, round(x0, 3), round(x1, 3)))
        for (m, a0, b0, a1, b1) in B[i + 1:]:
            if min(x1, a1) - max(x0, a0) > tol and min(y1, b1) - max(y0, b0) > tol: out.append(('OVERLAP', n, m))
    return out
