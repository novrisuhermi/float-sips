"""TikZ architecture figure of SAFE in the style of the FLOAT figure: real sparklines, learned kernel, attention,
routing, gate and the no-harm validation curve of the Queensland model. --public draws illustrative curves instead."""
import sys, json, numpy as np, torch
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'code'))
import data
PUB = '--public' in sys.argv; R = __import__('os').environ.get('FLOAT_RES', 'results'); D = f'{R}/QLD_p1'
d = data.load('QLD'); Y = d['Y'][0]; cal = d['cal']; tr, va, te = d['split']
sp = json.load(open(f'{R}/sips_QLD.json')); lags = sp['lags'] + [364]; w = np.array(sp['weights'] + [min(sp['weights'])])
Z, mu, sd = data.standardize(d); mu, sd = float(np.asarray(mu)[0]), float(np.asarray(sd)[0])
A = np.load(f'{D}/pred_FARXG_s0.npy') * sd + mu; S = np.load(f'{D}/pred_SAFE_s0.npy') * sd + mu
lo = np.load(f'{D}/qlo_SAFE_s0.npy') * sd + mu; hi = np.load(f'{D}/qhi_SAFE_s0.npy') * sd + mu
at = np.load(f'{D}/attn_SAFE_s0.npy'); ro = np.load(f'{D}/route_SAFE_s0.npy'); ga = np.load(f'{D}/gate_SAFE_s0.npy')
days = np.arange(tr + va, tr + va + te); yt = Y[days]
hol = (cal['hol'][days] > 0) & (cal['spec'][days] == 0); fest = cal['spec'][days] > 0; reg = ~hol & ~fest & ~(cal['ram'][days] > 0)
gain = np.abs(A - yt).mean(1) - np.abs(S - yt).mean(1); k = int(np.argmax(np.where(hol, gain, -1e9))); tgt = days[k]
st = torch.load(f'{D}/model_SAFE_s0.pt'); B = st['B'].numpy()
Phi, Psi = B @ st['enc.0.op.Cphi'].numpy(), B @ st['enc.0.op.Cpsi'].numpy(); wn = np.linalg.norm(st['enc.0.op.A'].numpy().reshape(Phi.shape[1], -1), axis=1)
Kts = np.abs(Phi @ np.diag(wn) @ Psi.T); Kc = Kts.reshape(8, 6, 8, 6).mean((1, 3)); Kc = (Kc - Kc.min()) / (Kc.max() - Kc.min())
G = B @ st['Cg'].numpy(); G = np.exp(G - G.max(1, keepdims=True)); G = G / G.sum(1, keepdims=True)
hist = json.load(open(f'{D}/info_SAFE_s0.json'))['hist']; v0 = float(((np.load(f'{D}/vpred_FARXG_s0.npy') - Z[0, tr:tr + va]) ** 2).mean())
vc = [(0, v0)] + [tuple(h) for h in hist]; bstep = json.load(open(f'{D}/info_SAFE_s0.json'))['best_step']
pi = np.abs(np.array(sp['per'][0]['pi'])); Ls = json.load(open(f'{R}/sips_long.json'))['QLD_2024']; keys = ['357', '364', '365', '371', '728']
if PUB:   # illustrative curves only (no data)
    t_ = np.linspace(0, 1, 48); base = 0.6 + 0.25 * np.sin(2 * np.pi * (t_ - 0.3)) + 0.18 * np.exp(-((t_ - 0.78) / 0.07) ** 2)
    Y = np.stack([base * (1 + 0.04 * np.sin(i)) + 0.02 * np.cos(7 * t_ + i) for i in range(len(Y))]); yt = Y[days]
    A[k] = base * 0.97; S[k] = base * 0.995; lo[k] = S[k] - 0.05; hi[k] = S[k] + 0.05


def spark(c, x0, y0, w, h, lo_=None, hi_=None):
    lo_ = c.min() if lo_ is None else lo_; hi_ = c.max() if hi_ is None else hi_; c = (c - lo_) / (hi_ - lo_ + 1e-9)
    return ' '.join(f'({x0 + w * i / (len(c) - 1):.3f},{y0 + h * v:.3f})' for i, v in enumerate(c) if i % 2 == 0 or i == len(c) - 1)


T = []
add = T.append
# ================= top row: structure discovery
add(r'\node[anchor=west, font=\scriptsize\bfseries, text=green!40!black] at (0.0,12.45) {STRUCTURE DISCOVERY AND ANCHOR (statistics)};')
add(r'\node[io, minimum width=2.6cm, minimum height=2.35cm] (agg) at (1.3,10.6) {};')
add(r'\node[anchor=north, font=\scriptsize\bfseries] at (1.3,11.72) {daily aggregate $y_d$};')
ym = Y[:tr].mean(1); ym = ym[::8]
add(r'\draw[gray!30!black, line width=0.45pt] plot coordinates {' + spark(ym, 0.15, 9.75, 2.3, 1.25) + '};')
add(r'\node[font=\tiny, text=gray!40!black] at (1.3,9.6) {training years};')
add(r'\node[far, minimum width=3.4cm, minimum height=2.35cm] (sips) at (4.65,10.6) {};')
add(r'\node[anchor=north, font=\scriptsize\bfseries] at (4.65,11.72) {SIPS: short lags};')
add(r'\node[font=\tiny, align=center] at (4.65,11.1) {$\pi(B)=a(B)/b(B)$\enspace BH-FDR};')
for j in range(14):
    hgt = 0.85 * pi[j] / pi.max(); x = 3.15 + 0.2 * j; on = (j + 1) in sp['lags']
    add(f'\\fill[{"green!50!black" if on else "gray!35"}] ({x:.2f},9.72) rectangle +(0.15,{hgt:.3f});')
add(r'\node[font=\tiny] at (3.22,9.58) {1}; \node[font=\tiny] at (4.42,9.58) {7}; \node[font=\tiny] at (5.82,9.58) {14};')
add(r'\node[far, minimum width=3.4cm, minimum height=2.35cm] (sipsl) at (8.45,10.6) {};')
add(r'\node[anchor=north, font=\scriptsize\bfseries] at (8.45,11.72) {SIPS-L: long lags};')
add(r'\node[font=\tiny, align=center] at (8.45,11.1) {$r_\varphi=\mathrm{corr}(\hat e_d,\hat e_{\varphi(d)})$\enspace BH-FDR};')
rm = max(abs(Ls[q]['r']) for q in keys)
for j, q in enumerate(keys):
    r = Ls[q]['r']; x = 7.15 + 0.55 * j; y0 = 10.12
    add(f'\\fill[{"green!50!black" if Ls[q]["selected"] else "gray!35"}] ({x:.2f},{y0:.2f}) rectangle +(0.36,{0.68 * r / rm:.3f});')
    add(f'\\node[font=\\tiny] at ({x + 0.18:.2f},9.62) {{{q if q != "Hijri" else "Hij."}}};')
add(r'\draw[gray!60, line width=0.3pt] (7.05,10.12) -- (9.95,10.12);')
add(r'\node[far, minimum width=4.1cm, minimum height=2.35cm] (anc) at (12.75,10.6) {};')
add(r'\node[anchor=north, font=\scriptsize\bfseries] at (12.75,11.72) {functional anchor $A_d(t)$};')
add(r'\node[font=\tiny, align=center] at (12.75,10.65) {$\alpha(t)+\sum_{\ell\in S\cup S_L}\!\int\!\beta_\ell(t,s)X_{d-\ell}(s)\,ds$\\[1pt]$+\,\gamma(t)^{\!\top}\kappa(c_d)$\\[2pt]ridge, closed form\\cross-fitted on 5 blocks};')
add(r'\node[io, minimum width=2.5cm, minimum height=2.35cm, align=center, font=\tiny] (set) at (16.6,10.6) {};')
add(r'\node[anchor=north, font=\scriptsize\bfseries] at (16.6,11.72) {screened structure};')
add(r'\node[font=\tiny, align=center] at (16.6,11.15) {$S\cup S_L=\{1,2,7,8,14,364\}$};')
for j, (l, ww) in enumerate(zip(lags, w / w.max())):
    x = 15.47 + 0.39 * j; add(f'\\fill[orange!70!black] ({x:.2f},9.85) rectangle +(0.22,{0.7 * ww:.3f});'); add(f'\\node[font=\\tiny] at ({x + 0.11:.2f},9.68) {{{l}}};')
add(r'\node[font=\tiny, text=gray!40!black] at (16.6,10.82) {prior $w_\ell\propto|\bar\pi_\ell|$};')
add(r'\draw[->] (agg) -- (sips); \draw[->] (sips) -- (sipsl); \draw[->] (sipsl) -- (anc); \draw[->] (anc) -- (set);')
# ================= middle row: neural correction
add(r'\node[anchor=west, font=\scriptsize\bfseries, text=blue!45!black] at (0.0,9.05) {NEURAL CORRECTION (functional experts)};')
add(r'\node[io, minimum width=2.6cm, minimum height=4.3cm] (in) at (1.3,6.35) {};')
add(r'\node[anchor=north, font=\scriptsize\bfseries] at (1.3,8.45) {functional tokens};')
toks = [('A_d', A[k], 'orange!80!black, densely dashed')] + [(f'd{{-}}{l}', Y[tgt - l], 'red!70!black' if (cal['hol'][tgt - l] > 0 or cal['spec'][tgt - l] > 0) else 'green!45!black') for l in lags]
for j, (lab, cur, col) in enumerate(toks):
    y0 = 7.62 - 0.5 * j; add(f'\\draw[{col}, line width=0.55pt] plot coordinates {{{spark(cur, 0.15, y0, 1.75, 0.36)}}};'); add(f'\\node[anchor=west, font=\\tiny] at (1.95,{y0 + 0.18:.2f}) {{${lab}$}};')
add(r'\node[font=\tiny, text=gray!40!black] at (1.3,4.35) {+ calendar $c_{d-\ell}$, lag $\ell$};')
add(r'\node[pro, minimum width=1.75cm, minimum height=2.2cm] (lift) at (3.75,6.35) {lift\\$W_{\rm in}[\tilde X,\gamma(t)]$\\[2pt]FiLM by\\$E_{\rm cal}(c_{d-\ell})$\\$+E_{\rm lag}(\ell)$};')
add(r'\node[enc, minimum width=1.75cm, minimum height=2.2cm, xshift=2.2pt, yshift=2.2pt] at (5.95,6.35) {};')
add(r'\node[enc, minimum width=1.75cm, minimum height=2.2cm] (fko) at (5.95,6.35) {FKO block\\$\times2$\\[2pt]$v+F\big(Wv$\\$+\!\int\!\kappa v\big)$};')
add(r'\node[att, minimum width=2.05cm, minimum height=2.2cm] (att) at (8.3,6.35) {daypart token\\attention\\($H{=}4$ heads)\\[2pt]$\sum_h g_h(t)\sum_k a_{kh}V_k$};')
add(r'\node[att, font=\tiny, minimum width=3.6cm] (q) at (8.3,8.15) {query: target-day calendar $c_d$\\bias: $\beta_h\log w_\ell$ (SIPS), anchor $w{=}1$};')
add(r'\node[enc, minimum width=1.6cm, minimum height=2.2cm] (dec) at (10.55,6.35) {FiLM by $c_d$\\[2pt]FKO\\decoder};')
add(r'\node[hd, minimum width=2.15cm, minimum height=2.9cm] (moe) at (12.75,6.35) {};')
add(r'\node[anchor=north, font=\tiny\bfseries] at (12.75,7.75) {calendar MoE};')
for e in range(4):
    y = 7.2 - 0.38 * e; add(f'\\node[blk, fill=white, font=\\tiny, minimum width=0.85cm, minimum height=0.28cm] (e{e}) at (12.3,{y:.2f}) {{$f_{e + 1}$}};')
    add(f'\\fill[violet!70!black] (12.8,{y - 0.08:.2f}) rectangle +({0.8 * ro[k, e]:.3f},0.16);')
add(r'\node[font=\tiny, align=center] at (12.75,5.25) {router $\pi_e(c_d)$\\$[r,\ell,u]=\sum_e\pi_ef_e$};')
add(r'\node[blk, fill=teal!8, draw=teal!60!black, minimum width=1.45cm, minimum height=2.2cm] (gate) at (14.65,6.35) {};')
add(r'\node[anchor=north, font=\tiny\bfseries] at (14.65,7.4) {gate $g(t,c_d)$};')
add(r'\draw[teal!60!black, line width=0.6pt] plot coordinates {' + spark(ga[k], 14.05, 5.75, 1.2, 1.0, 0.0, 1.0) + '};')
add(r'\draw[gray!50, line width=0.3pt] (14.05,5.75) -- (15.25,5.75); \node[font=\tiny] at (14.65,5.5) {$0\le g\le1$};')
add(r'\node[op] (plus) at (15.85,6.35) {$+$};')
add(r'\node[io, minimum width=2.5cm, minimum height=2.9cm] (out) at (17.3,6.35) {};')
add(r'\node[anchor=north, font=\tiny\bfseries] at (17.3,7.75) {$\widehat X_d(t)$, 80\% interval};')
y_lo, y_hi = min(lo[k].min(), yt[k].min(), A[k].min()), max(hi[k].max(), yt[k].max(), A[k].max())
ls_, hs_ = spark(lo[k], 16.2, 5.45, 2.2, 1.85, y_lo, y_hi).split(' '), spark(hi[k], 16.2, 5.45, 2.2, 1.85, y_lo, y_hi).split(' ')
add(r'\fill[red!15] ' + ' -- '.join(ls_) + ' -- ' + ' -- '.join(hs_[::-1]) + ' -- cycle;')
add(r'\draw[black, line width=0.6pt] plot coordinates {' + spark(yt[k], 16.2, 5.45, 2.2, 1.85, y_lo, y_hi) + '};')
add(r'\draw[orange!80!black, densely dashed, line width=0.55pt] plot coordinates {' + spark(A[k], 16.2, 5.45, 2.2, 1.85, y_lo, y_hi) + '};')
add(r'\draw[red!70!black, line width=0.65pt] plot coordinates {' + spark(S[k], 16.2, 5.45, 2.2, 1.85, y_lo, y_hi) + '};')
add(r'\node[font=\tiny, anchor=south] at (17.3,4.98) {\textcolor{black}{---}\,actual\; \textcolor{orange!80!black}{- -}\,anchor\; \textcolor{red!70!black}{---}\,SAFE};')
add(r'\node[far, minimum width=12.9cm, minimum height=0.5cm] (anch) at (8.8,3.95) {anchor path\quad $\widehat X_d=A_d+g(t,c_d)\,\sigma_d\,r_d(t)$\quad (update 0 of training: $r\equiv0$, SAFE $=$ anchor)};')
for a_, b_ in [('in.east |- lift', 'lift'), ('lift', 'fko'), ('fko', 'att'), ('att', 'dec'), ('dec', 'moe'), ('moe', 'gate'), ('gate', 'plus'), ('plus', 'out')]:
    add(f'\\draw[->] ({a_}) -- ({b_});')
add(r'\draw[->] (q) -- (att); \draw[->] (anch.east) -| (plus); \draw[->, green!40!black] (anc.south) -- (12.75,9.3) -- (2.75,9.3) -- (2.75,7.81) -- (2.6,7.81);')
add(r'\draw[->, green!40!black] (anc.south) ++(0.6,0) -- (13.35,9.3) -- (15.58,9.3) -- (15.58,4.2) -- (15.25,4.2) -- (anch.east);')
add(r'\draw[->, orange!70!black, densely dashed] (set.south) -- (16.6,8.85) -- (8.3,8.85) -- (q.north);')
# ================= bottom zooms
add(r'\node[anchor=west, font=\scriptsize\bfseries, text=gray!35!black] at (0.0,3.35) {INSIDE THE TRAINED EAST JAVA MODEL};')
add(r'\draw[zoom] (0,0) rectangle (4.4,3.1); \node[anchor=north west, font=\scriptsize\bfseries] at (0.05,3.07) {(a) FKO block};')
add(r'\node[font=\scriptsize] (v0) at (0.22,1.35) {$v$}; \node[blk, fill=blue!12, font=\tiny] (ln) at (0.78,1.35) {Norm};')
add(r'\node[blk, fill=white, font=\tiny, minimum width=0.9cm] (w1) at (1.72,1.95) {$W_1$}; \node[blk, fill=white, font=\tiny, minimum width=0.9cm] (ki) at (1.72,0.75) {$\int\!\kappa(t,s)\cdot ds$};')
add(r'\node[op] (s1) at (2.48,1.35) {$+$}; \node[blk, fill=violet!10, font=\tiny] (ge) at (2.48,0.35) {GELU}; \node[op] (s2) at (2.95,1.35) {$+$};')
add(r'\draw[->] (v0) -- (ln); \draw[->] (ln) |- (w1); \draw[->] (ln) |- (ki); \draw[->] (w1) -| (s1); \draw[->] (ki) -| (s1); \draw[->] (s1) -- (ge); \draw[->] (ge) -| (s2); \draw[->] (0.42,1.35) -- (0.42,2.55) -| (s2);')
for i in range(8):
    for j in range(8): add(f'\\fill[blue!{int(8 + 82 * Kc[i, j])}!white] ({3.2 + 0.13 * j:.2f},{2.2 - 0.13 * i:.2f}) rectangle +(0.13,-0.13);')
add(r'\node[font=\tiny, align=center] at (3.72,0.92) {learned\\$|\kappa(t,s)|$};')
add(r'\draw[zoom] (4.6,0) rectangle (9.0,3.1); \node[anchor=north west, font=\scriptsize\bfseries] at (4.65,3.07) {(b) daypart token attention};')
hc = ['red!70!black', 'orange!80!black', 'green!45!black', 'blue!60!black']
for h in range(4): add(f'\\draw[{hc[h]}, line width=0.55pt] plot coordinates {{{spark(G[:, h], 4.8, 0.45, 1.75, 1.6, 0.0, 1.0)}}};')
add(r'\draw[gray!50, line width=0.3pt] (4.8,0.45) -- (6.55,0.45); \node[font=\tiny] at (5.68,0.22) {daypart gates $g_h(t)$};')
labs_ = ['$A_d$'] + [f'${l}$' for l in lags]
for i in range(at.shape[1]):
    add(f'\\node[font=\\tiny, anchor=east] at (7.25,{2.5 - 0.3 * i:.2f}) {{{labs_[i]}}};')
    for h in range(at.shape[2]): add(f'\\fill[orange!{int(5 + 90 * at[k, i, h])}!white] ({7.3 + 0.38 * h:.2f},{2.65 - 0.3 * i:.2f}) rectangle +(0.36,-0.28);')
add(r'\node[font=\tiny] at (8.05,0.22) {attention $a_{kh}$};')
add(r'\draw[zoom] (9.2,0) rectangle (13.6,3.1); \node[anchor=north west, font=\scriptsize\bfseries] at (9.25,3.07) {(c) calendar routing and gate};')
tc = [('regular', reg, 'gray!60!black'), ('holiday', hol, 'orange!80!black'), ('festival', fest, 'red!70!black')]
for e in range(4):
    for j, (nm, msk, col) in enumerate(tc): add(f'\\fill[{col}] ({9.45 + 0.52 * e + 0.14 * j:.2f},0.55) rectangle +(0.12,{1.6 * ro[msk, e].mean():.3f});')
    add(f'\\node[font=\\tiny] at ({9.65 + 0.52 * e:.2f},0.38) {{$f_{e + 1}$}};')
for nm, msk, col in tc: add(f'\\draw[{col}, line width=0.6pt] plot coordinates {{{spark(ga[msk].mean(0), 11.65, 0.55, 1.75, 1.8, 0.0, 1.0)}}};')
add(r'\node[font=\tiny, align=left, anchor=north west] at (9.4,2.75) {\textcolor{gray!60!black}{$\blacksquare$} regular \textcolor{orange!80!black}{$\blacksquare$} holiday \textcolor{red!70!black}{$\blacksquare$} festival};')
add(r'\node[font=\tiny] at (10.4,0.18) {routing $\pi_e(c)$}; \node[font=\tiny] at (12.5,0.18) {gate $g(t,c)$};')
add(r'\draw[zoom] (13.8,0) rectangle (18.45,3.1); \node[anchor=north west, font=\scriptsize\bfseries] at (13.85,3.07) {(d) no-harm selection};')
vs = np.array([v for _, v in vc]); xs = np.array([s for s, _ in vc]); vmin, vmax = vs.min(), vs.max()
pts = ' '.join(f'({14.2 + 2.3 * s / max(xs.max(), 1):.3f},{0.6 + 1.7 * (v - vmin) / (vmax - vmin + 1e-9):.3f})' for s, v in vc)
add(r'\draw[blue!60!black, line width=0.55pt] plot[mark=*, mark size=0.6pt] coordinates {' + pts + '};')
y0v = 0.6 + 1.7 * (v0 - vmin) / (vmax - vmin + 1e-9); yb = 0.6 + 1.7 * (min(vs) - vmin) / (vmax - vmin + 1e-9); xb = 14.2 + 2.3 * bstep / max(xs.max(), 1)
add(f'\\fill[orange!80!black] (14.2,{y0v:.3f}) circle (1.6pt); \\node[font=\\tiny, anchor=south west] at (14.2,{y0v + 0.05:.3f}) {{update 0 = anchor}};')
add(f'\\node[red!70!black, font=\\scriptsize] at ({xb:.3f},{yb:.3f}) {{$\\star$}}; \\node[font=\\tiny, anchor=west, red!70!black] at ({xb + 0.08:.3f},{yb + 0.02:.3f}) {{best: {bstep}}};')
add(r'\draw[gray!50, line width=0.3pt] (14.2,0.5) -- (16.55,0.5); \node[font=\tiny] at (15.35,0.22) {validation MSE vs.\ updates};')
add(r'\node[font=\tiny, align=left, anchor=west] at (16.65,1.6) {refit on\\train + val\\3 seeds\\conformal\\$[L-\hat q,\,U+\hat q]$};')
add(r'\draw[gray!60, dashed] (fko.south west) -- (0,3.1); \draw[gray!60, dashed] (fko.south east) -- (4.4,3.1); \draw[gray!60, dashed] (att.south) -- (6.8,3.1); \draw[gray!60, dashed] (moe.south) -- (11.4,3.1); \draw[gray!60, dashed] (plus.south) -- (16.1,3.1);')
pre = r"""\documentclass[tikz,border=3pt]{standalone}
\usepackage{amsmath,amssymb}
\usetikzlibrary{arrows.meta,calc}
\begin{document}
\begin{tikzpicture}[font=\scriptsize, >={Stealth[length=1.4mm]},
 blk/.style={draw, rounded corners=2pt, align=center, inner sep=2pt, line width=0.5pt},
 pro/.style={blk, fill=red!7, draw=red!55!black}, enc/.style={blk, fill=blue!7, draw=blue!55!black},
 att/.style={blk, fill=orange!14, draw=orange!75!black}, hd/.style={blk, fill=violet!9, draw=violet!60!black},
 far/.style={blk, fill=green!9, draw=green!45!black}, io/.style={blk, fill=gray!6, draw=gray!60!black},
 op/.style={circle, draw, inner sep=0.5pt, fill=white, font=\scriptsize}, zoom/.style={draw=gray!65, dashed, rounded corners=3pt, line width=0.5pt}]
"""
open('fig_safe_arch_public.tex' if PUB else 'fig_safe_arch.tex', 'w').write(pre + '\n'.join(T) + '\n\\end{tikzpicture}\n\\end{document}\n')
print('target day', d['dates'][tgt].date(), 'anchor MAE', float(np.abs(A[k] - yt[k]).mean()), 'SAFE MAE', float(np.abs(S[k] - yt[k]).mean()))
