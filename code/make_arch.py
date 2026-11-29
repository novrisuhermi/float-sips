"""Writes the TikZ architecture figure with real sparklines and the learned FKO kernel of the East Java model."""
import sys, json, numpy as np, torch
sys.path.insert(0, '/home/claude/code'); import data
d = data.load('EJ'); Y = d['Y'][0]; cal = d['cal']; tr, va, te = d['split']
lags = json.load(open('/home/claude/res/sips_EJ.json'))['lags']
cand = [k for k in range(tr + va + 14, len(Y) - 8) if cal['hol'][k - 1] == 1 and cal['hol'][k] == 0 and cal['spec'][k] == 0 and 1 <= cal['dow'][k] <= 4]
tgt = cand[0]
def spark(c, x0, y0, w, h):
    c = (c - c.min()) / (c.max() - c.min() + 1e-9)
    return ' '.join(f'({x0 + w * i / 47:.3f},{y0 + h * v:.3f})' for i, v in enumerate(c) if i % 2 == 0 or i == 47)
st = torch.load('/home/claude/res/EJ/model_FLOAT_sips_s0.pt')
B = st['B'].numpy(); Phi = B @ st['enc.0.op.Cphi'].numpy(); Psi = B @ st['enc.0.op.Cpsi'].numpy(); w = np.linalg.norm(st['enc.0.op.A'].numpy().reshape(len(Phi[0]), -1), axis=1)
Kts = np.abs(Phi @ np.diag(w) @ Psi.T); Kc = Kts.reshape(8, 6, 8, 6).mean((1, 3)); Kc = (Kc - Kc.min()) / (Kc.max() - Kc.min())
cells = '\n'.join(f'\\fill[blue!{int(8 + 82 * Kc[i, j])}!white] ({3.70 + 0.13 * j:.2f},{2.95 - 0.13 * i:.2f}) rectangle +(0.13,-0.13);' for i in range(8) for j in range(8))
tok = []
for k, l in enumerate(lags):
    y0 = 6.95 - 0.55 * k; dd = tgt - l; sp = cal['hol'][dd] == 1 or cal['spec'][dd] > 0
    tok.append(f'\\draw[{"red!70!black" if sp else "green!45!black"}, line width=0.55pt] plot coordinates {{{spark(Y[dd], 0.2, y0, 1.45, 0.38)}}};')
    tok.append(f'\\node[anchor=west, font=\\tiny] at (1.68,{y0 + 0.19:.2f}) {{$d{{-}}{l}$}};')
out = spark(Y[tgt], 14.75, 5.55, 2.9, 1.1)
net = []
layers = [(12.75, 10, 'green!50!black'), (14.2, 7, 'blue!60!black'), (15.55, 7, 'orange!80!black'), (16.95, 6, 'red!70!black')]
P = []
for x, n, c in layers:
    ys = np.linspace(0.85, 2.95, n); P.append([(x, y) for y in ys])
for a, b in zip(P[:-1], P[1:]):
    for p in a:
        for q in b: net.append(f'\\draw[gray!45, line width=0.2pt] ({p[0]:.2f},{p[1]:.2f}) -- ({q[0]:.2f},{q[1]:.2f});')
for (x, n, c), pp in zip(layers, P):
    for p in pp: net.append(f'\\fill[{c}] ({p[0]:.2f},{p[1]:.2f}) circle (0.075);')
tikz = r"""\begin{tikzpicture}[font=\scriptsize, >={Stealth[length=1.4mm]},
 blk/.style={draw, rounded corners=2pt, align=center, inner sep=2pt, line width=0.5pt},
 pro/.style={blk, fill=red!7, draw=red!55!black}, enc/.style={blk, fill=blue!7, draw=blue!55!black},
 att/.style={blk, fill=orange!14, draw=orange!75!black}, hd/.style={blk, fill=violet!9, draw=violet!60!black},
 far/.style={blk, fill=green!9, draw=green!45!black}, io/.style={blk, fill=gray!6, draw=gray!60!black},
 op/.style={circle, draw, inner sep=0.5pt, fill=white, font=\scriptsize}, zoom/.style={draw=gray!65, dashed, rounded corners=3pt, line width=0.5pt}]
% ---------------- main pipeline
\node[io, minimum width=2.25cm, minimum height=3.45cm] (in) at (1.12,5.95) {};
\node[anchor=north, font=\scriptsize\bfseries] at (1.12,7.62) {selected days};
""" + '\n'.join(tok) + r"""
\node[font=\tiny, text=gray!40!black] at (1.0,4.42) {+ calendar $c_{d-\ell}$};
\node[pro, minimum width=1.75cm, minimum height=1.9cm] (lift) at (3.55,6.0) {lift\\$W_{\rm in}[\tilde X,\gamma(t)]$\\[2pt]FiLM by\\$E_{\rm cal}(c_{d-\ell})$\\$+E_{\rm lag}(\ell)$};
\node[enc, minimum width=1.75cm, minimum height=1.9cm, xshift=2.2pt, yshift=2.2pt] at (5.85,6.0) {};
\node[enc, minimum width=1.75cm, minimum height=1.9cm] (fko) at (5.85,6.0) {FKO block\\$\times2$\\[2pt]$v+F\big(Wv$\\$+\!\int\!\kappa v\big)$};
\node[att, minimum width=2.0cm, minimum height=1.9cm] (att) at (8.3,6.0) {daypart lag\\attention\\($H$ heads)\\[2pt]$\sum_h g_h(t)\sum_\ell\alpha_{\ell h}V_\ell$};
\node[enc, minimum width=1.75cm, minimum height=1.9cm] (dec) at (10.75,6.0) {FiLM by $c_d$\\[2pt]FKO\\decoder};
\node[hd, minimum width=1.45cm, minimum height=1.9cm] (head) at (12.85,6.0) {pointwise\\MLP head\\[2pt]$\hat y_{\rm NN}(t)$};
\node[op] (plus) at (14.25,6.0) {$+$};
\node[io, minimum width=3.3cm, minimum height=1.9cm] (out) at (16.25,6.0) {};
\draw[red!70!black, line width=0.7pt] plot coordinates {""" + out + r"""};
\node[font=\tiny, anchor=north] at (16.25,5.5) {$\widehat X_d(t)$, 48 half-hours};
\node[att, font=\tiny, minimum width=3.4cm] (q) at (8.3,7.55) {query: calendar of target day $c_d$\\prior: $\lambda_h\log w_\ell$ (SIPS)};
\node[far, minimum width=9.6cm, minimum height=0.55cm] (far) at (8.2,4.45) {FAR path\quad $\alpha(t)+\sum_{\ell}\int\beta_\ell(t,s)\,\tilde X_{d-\ell}(s)\,ds$\quad (warm start: closed-form ridge)};
\draw[->] (in.east |- lift) -- (lift); \draw[->] (lift) -- (fko); \draw[->] (fko) -- (att); \draw[->] (att) -- (dec); \draw[->] (dec) -- (head); \draw[->] (head) -- (plus); \draw[->] (plus) -- (out);
\draw[->] (q) -- (att); \draw[->] (2.25,4.45) -- (far.west); \draw[->] (far.east) -| (plus);
\draw[->, red!65!black, dashed] (out.north) -- (16.25,8.05) -- node[above, font=\tiny, pos=0.5] {recursive: forecasts become inputs for days $d{+}1,\dots,d{+}6$} (1.12,8.05) -- (in.north);
% ---------------- zoom (a) FKO block
\draw[zoom] (0,0) rectangle (5.45,3.75); \node[anchor=north west, font=\scriptsize\bfseries] at (0.05,3.72) {(a) FKO block};
\draw[gray!60, dashed] (fko.south west) -- (0,3.75); \draw[gray!60, dashed] (fko.south east) -- (5.45,3.75);
\node[font=\scriptsize] (v0) at (0.35,1.55) {$v$};
\node[blk, fill=blue!12] (ln) at (1.15,1.55) {Norm};
\node[blk, fill=white, minimum width=1.25cm] (w1) at (2.55,2.25) {Linear $W_1$};
\node[blk, fill=white, minimum width=1.25cm, align=center] (ki) at (2.55,0.85) {$\int_0^1\!\kappa(t,s)\,\cdot\,ds$};
\node[op] (s1) at (3.55,1.55) {$+$};
\node[blk, fill=violet!10] (ge) at (4.05,0.5) {GELU};
\node[blk, fill=white] (w2) at (4.85,0.5) {$W_2$};
\node[op] (s2) at (4.85,1.55) {$+$};
\draw[->] (v0) -- (ln); \draw[->] (ln) |- (w1); \draw[->] (ln) |- (ki); \draw[->] (w1) -| (s1); \draw[->] (ki) -| (s1);
\draw[->] (s1) |- (ge); \draw[->] (ge) -- (w2); \draw[->] (w2) -- (s2); \draw[->] (0.6,1.55) -- (0.6,3.27) -| (s2);
""" + cells + r"""
\node[font=\tiny, anchor=south] at (4.22,2.97) {learned $\kappa(t,s)$};
\node[font=\tiny, text=gray!40!black] at (2.2,0.2) {$\kappa=\sum_r\varphi_rA_r\psi_r$ (B-splines)};
% ---------------- zoom (b) attention
\draw[zoom] (5.7,0) rectangle (11.75,3.75); \node[anchor=north west, font=\scriptsize\bfseries] at (5.75,3.72) {(b) daypart lag attention, head $h$};
\draw[gray!60, dashed] (att.south west) -- (5.7,3.75); \draw[gray!60, dashed] (att.south east) -- (11.75,3.75);
\node[blk, fill=orange!12, text width=2.9cm] (Q) at (7.25,2.85) {$Q$: $W^Q_h(E_{\rm cal}(c_d){+}q_0)$};
\node[blk, fill=orange!12, text width=2.6cm] (K) at (7.25,2.0) {$K$: $W^K_h[s_{\ell h};z_\ell]$}; \node[font=\tiny, text=gray!40!black] at (7.25,1.45) {$s_{\ell h}=\int\rho_h v_\ell\,dt$};
\node[blk, fill=orange!12, text width=2.6cm] (V) at (7.25,0.6) {$V$: $W_V\,v_\ell(t)$};
\node[blk, fill=white] (dot) at (9.25,2.3) {$q_h^\top k_{\ell h}/\sqrt{c}$};
\node[blk, fill=white] (bias) at (10.85,2.3) {$+\lambda_h\log w_\ell$};
\node[blk, fill=white] (sm) at (10.85,1.4) {softmax over $\ell$};
\node[blk, fill=white] (mix) at (9.25,0.6) {$\sum_\ell\alpha_{\ell h}V_\ell(t)$};
\node[blk, fill=white] (gate) at (10.85,0.6) {$\times\,g_h(t)$};
\draw[->] (Q) -| (dot); \draw[->] (K) -| (dot); \draw[->] (dot) -- (bias); \draw[->] (bias) -- (sm); \draw[->] (sm) -| (mix); \draw[->] (V) -- (mix); \draw[->] (mix) -- (gate);
% ---------------- zoom (c) network view
\draw[zoom] (12.0,0) rectangle (17.95,3.75); \node[anchor=north west, font=\scriptsize\bfseries] at (12.05,3.72) {(c) network view};
""" + '\n'.join(net) + r"""
\draw[green!45!black, dashed, line width=0.6pt, ->] (12.75,3.0) to[out=35, in=145] node[above, font=\tiny] {FAR skip path} (16.95,3.0);
\node[font=\tiny, align=center] at (12.75,0.38) {spline scores\\of $\tilde X_{d-\ell}$};
\node[font=\tiny] at (14.2,0.45) {FKO};
\node[font=\tiny] at (15.55,0.45) {lag attention};
\node[font=\tiny, align=center] at (16.95,0.38) {$\widehat X_d(t_i)$\\$i=1,\dots,48$};
\end{tikzpicture}
"""
open('/home/claude/paper/fig_arch.tex', 'w').write(tikz)
print('arch written; target', d['dates'][tgt].date())
