# Checks that no text of Fig. 1 leaves its panel or overlaps another text; executed inside tools/fig1_web.py.
fig.canvas.draw(); r_ = fig.canvas.get_renderer(); W_, H_ = fig.get_size_inches() * fig.dpi
def fbox(a):
    bb = a.get_window_extent(r_)
    bp = a.get_bbox_patch() if hasattr(a, 'get_bbox_patch') else None
    if bp is not None: bb = bp.get_window_extent(r_)
    return bb.x0 / W_, bb.x1 / W_, bb.y0 / H_, bb.y1 / H_
arts = list(fig.texts)
for ax_ in fig.axes:
    arts += list(ax_.texts) + [ax_.title, ax_._left_title, ax_._right_title]
    if ax_.axison: arts += [ax_.xaxis.label, ax_.yaxis.label] + [t_ for t_ in ax_.get_xticklabels() + ax_.get_yticklabels() if t_.get_window_extent(r_).width > 0]
    lg = ax_.get_legend()
    if lg is not None: arts += list(lg.get_texts())
arts = [a for a in arts if a.get_visible() and a.get_text().strip()]
bad, boxes = [], []
for a in arts:
    x0, x1, y0, y1 = fbox(a); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    home = [k for k, (px0, px1, (py0, py1)) in PAN.items() if px0 <= cx <= px1 and py0 <= cy <= py1]
    boxes.append((a.get_text()[:28], home[0] if home else '-', x0, x1, y0, y1))
    if not home: bad.append(('outside', a.get_text()[:40])); continue
    px0, px1, (py0, py1) = PAN[home[0]]
    if x0 < px0 + 0.003 or x1 > px1 - 0.003 or y0 < py0 + 0.003 or y1 > py1 - 0.003:
        bad.append((home[0], a.get_text()[:40], 'L%.3f R%.3f B%.3f T%.3f' % (x0 - px0, px1 - x1, y0 - py0, py1 - y1)))
ov = []
for i in range(len(boxes)):
    for j in range(i + 1, len(boxes)):
        a, b = boxes[i], boxes[j]
        if a[1] != b[1]: continue
        w = min(a[3], b[3]) - max(a[2], b[2]); h = min(a[5], b[5]) - max(a[4], b[4])
        if w > 0.002 and h > 0.002: ov.append((a[1], a[0], b[0]))
print('OUT OF PANEL', len(bad)); [print(' ', x) for x in bad]
print('TEXT OVERLAPS', len(ov)); [print(' ', x) for x in ov]
