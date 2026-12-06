"""FLOAT: Functional Lag-Operator ATtention network.

Input  : K daily lag curves X_{d-l}(t) (l in the SIPS lag set L), calendar of the lag days and of
         the target day.
Output : the target-day curve X_d(t) on the m-point grid.
Layers : (i)  lifting + calendar/lag FiLM conditioning of every functional lag token,
         (ii) functional kernel operator (FKO) blocks  v(t) <- v(t) + F( W v(t) + int k(t,s) v(s) ds )
              with low-rank spline kernels k(t,s) = sum_r phi_r(t) A_r psi_r(s)  (cumulative effects),
         (iii) time-of-day lag attention: H heads with smooth partition-of-unity weights g_h(t); head h pools
              each token over its time-of-day segment, a target-day calendar query scores the lags
              (plus the SIPS prior log-weight), and the attended functions are recombined through g_h(t),
         (iv) target-day FKO decoder and pointwise projection,
         (v)  linear functional autoregressive path  alpha(t) + sum_l int beta_l(t,s) X_{d-l}(s) ds.
"""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.interpolate import BSpline


def bspline_basis(m, nb, degree=3):
    t = (np.arange(m) + 0.5) / m
    knots = np.r_[[0.0] * degree, np.linspace(0, 1, nb - degree + 1), [1.0] * degree]
    return np.stack([BSpline(knots, np.eye(nb)[k], degree)(t) for k in range(nb)], 1)


class FKO(nn.Module):
    """Functional kernel operator: u -> W u + K u,  (K u)(t) = sum_r phi_r(t) A_r int psi_r(s) u(s) ds."""
    def __init__(self, c, B, rank):
        super().__init__()
        nb = B.shape[1]
        self.register_buffer('B', B)
        self.Cphi = nn.Parameter(torch.randn(nb, rank) / math.sqrt(nb))
        self.Cpsi = nn.Parameter(torch.randn(nb, rank) / math.sqrt(nb))
        self.A = nn.Parameter(torch.randn(rank, c, c) / math.sqrt(c * rank))
        self.W = nn.Linear(c, c)

    def forward(self, u):
        m = u.shape[-2]
        Psi, Phi = self.B @ self.Cpsi, self.B @ self.Cphi
        proj = torch.einsum('...mc,mr->...rc', u, Psi) / m
        mix = torch.einsum('...rc,rcd->...rd', proj, self.A)
        return self.W(u) + torch.einsum('mr,...rd->...md', Phi, mix)


class OpBlock(nn.Module):
    def __init__(self, c, B, rank, drop, use_fko=True):
        super().__init__()
        self.ln = nn.LayerNorm(c)
        self.op = FKO(c, B, rank) if use_fko else nn.Linear(c, c)
        self.ff = nn.Linear(c, c)
        self.drop = nn.Dropout(drop)

    def forward(self, v):
        return v + self.drop(self.ff(F.gelu(self.op(self.ln(v)))))


class CalEmb(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dow, self.hol, self.spec, self.ram = nn.Embedding(7, c), nn.Embedding(2, c), nn.Embedding(16, c), nn.Embedding(2, c)
        self.doy = nn.Linear(4, c)

    def forward(self, cal):
        a = 2 * math.pi * cal['doy']
        f = torch.stack([torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)], -1)
        return self.dow(cal['dow']) + self.hol(cal['hol']) + self.spec(cal['spec']) + self.ram(cal['ram']) + self.doy(f)


class FLOAT(nn.Module):
    def __init__(self, m, c=32, nb=12, rank=8, heads=4, n_enc=2, n_dec=1, drop=0.1, jmax=14,
                 use_cal=True, use_attn=True, use_fko=True, use_lin=True, use_prior=True, n_tf=3, long_lags=False):
        super().__init__()
        self.m, self.c, self.H = m, c, heads
        self.use_cal, self.use_attn, self.use_lin, self.use_prior = use_cal, use_attn, use_lin, use_prior
        B = torch.tensor(bspline_basis(m, nb), dtype=torch.float32)
        self.register_buffer('B', B)
        t = (torch.arange(m) + 0.5) / m
        tf = torch.cat([torch.stack([torch.sin(2 * math.pi * k * t), torch.cos(2 * math.pi * k * t)], -1)
                        for k in range(1, n_tf + 1)], -1)
        self.register_buffer('tf', tf)
        self.lift = nn.Linear(1 + 2 * n_tf, c)
        self.cal = CalEmb(c) if use_cal else None
        self.long_lags = long_lags   # long-range lag tokens (e.g. one year back) get their own 'weeks back' category
        self.lag_mod = nn.Embedding(7, c); self.lag_wk = nn.Embedding(4 if long_lags else 3, c)
        self.film_in = nn.Linear(c, 2 * c)
        self.enc = nn.ModuleList([OpBlock(c, B, rank, drop, use_fko) for _ in range(n_enc)])
        # time-of-day weights g_h(t) = softmax_h(B C_g); initialised to tile the day
        cen = torch.linspace(0, 1, nb)
        hc = (torch.arange(heads) + 0.5) / heads
        self.Cg = nn.Parameter(-((cen[:, None] - hc[None]) ** 2) / (2 * 0.12 ** 2))
        self.dk = c
        self.q0 = nn.Parameter(torch.zeros(c))
        self.Wq = nn.Parameter(torch.randn(heads, c, c) / math.sqrt(c))
        self.Wk = nn.Parameter(torch.randn(heads, 2 * c, c) / math.sqrt(2 * c))
        self.beta = nn.Parameter(torch.ones(heads))
        self.Wv = nn.Linear(c, c); self.Wo = nn.Linear(c, c)
        self.static = nn.Parameter(torch.zeros(jmax + 1))  # used when use_attn=False
        self.film_out = nn.Linear(c, 2 * c)
        self.dec = nn.ModuleList([OpBlock(c, B, rank, drop, use_fko) for _ in range(n_dec)])
        self.ln_out = nn.LayerNorm(c)
        self.head1, self.head2 = nn.Linear(c, c), nn.Linear(c, 1)
        if use_lin:
            self.Clin = nn.Parameter(torch.zeros(jmax + 1, nb, nb))
            self.alpha = nn.Parameter(torch.zeros(nb))

    @torch.no_grad()
    def far_init(self, xl, y, lags, xv, yv, lam_grid=(1e-3, 1e-2, 1e-1, 1.0, 10.0)):
        """Warm start: closed-form ridge FAR in the instance-normalised space of forward(); the
        neural correction starts at zero (zero-initialised output layer)."""
        def prep(xl, y):
            mu = xl.mean((1, 2)); sd = xl.std((1, 2)) + 1e-3
            x = (xl - mu[:, None, None]) / sd[:, None, None]; yt = (y - mu[:, None]) / sd[:, None]
            sc = torch.einsum('bkm,mn->bkn', x, self.B) / self.m
            return torch.cat([sc.reshape(len(x), -1), torch.ones(len(x), 1)], 1).double(), yt.double()
        F, Yt = prep(xl, y); Fv, Yv = prep(xv, yv)
        Bd = self.B.double(); Pm = torch.linalg.solve(Bd.T @ Bd, Bd.T)
        A = Yt @ Pm.T; G = F.T @ F; R = F.T @ A; n = len(F); best = None
        for lam in lam_grid:
            W = torch.linalg.solve(G + lam * n * 1e-3 * torch.eye(G.shape[0], dtype=torch.float64), R)
            v = float(((Fv @ W @ Bd.T - Yv) ** 2).mean())
            if best is None or v < best[0]:
                best = (v, lam, W)
        W = best[2].float(); nb = self.B.shape[1]
        for k, l in enumerate(lags):
            self.Clin.data[int(l)] = W[k * nb:(k + 1) * nb, :].T
        self.alpha.data = W[-1].clone()
        nn.init.zeros_(self.head2.weight); nn.init.zeros_(self.head2.bias)
        return best[1], best[0]

    def gates(self):
        return torch.softmax(self.B @ self.Cg, dim=-1)  # (m, H)

    def forward(self, xl, lags, prior, cal_l=None, cal_t=None, return_attn=False, mask=None):
        """xl: (b,K,m) lag curves (globally standardised); lags: (b,K) long; prior: (b,K) log-weights."""
        b, K, m = xl.shape
        mu = xl.mean((1, 2)); sd = xl.std((1, 2)) + 1e-3
        x = (xl - mu[:, None, None]) / sd[:, None, None]
        v = self.lift(torch.cat([x[..., None], self.tf.expand(b, K, m, -1)], -1))
        wk = torch.clamp(lags // 7, max=2)
        if self.long_lags: wk = torch.where(lags > 21, torch.full_like(wk, 3), wk)
        z = self.lag_mod(lags % 7) + self.lag_wk(wk)
        if self.use_cal:
            z = z + self.cal(cal_l)
        sc, sh = self.film_in(z).chunk(2, -1)
        v = v * (1 + sc[:, :, None]) + sh[:, :, None]
        for blk in self.enc:
            v = blk(v)
        G = self.gates()                                   # (m,H)
        zt = self.cal(cal_t) if self.use_cal else self.q0.expand(b, -1)
        val = self.Wv(v)                                   # (b,K,m,c)
        if self.use_attn:
            rho = G / G.sum(0, keepdim=True)
            s = torch.einsum('bkmc,mh->bkhc', v, rho)      # time-of-day token summaries
            q = torch.einsum('bc,hcd->bhd', zt + self.q0, self.Wq)
            kk = torch.einsum('bkhc,hcd->bkhd', torch.cat([s, z[:, :, None].expand(b, K, self.H, self.c)], -1), self.Wk)
            logit = torch.einsum('bhd,bkhd->bkh', q, kk) / math.sqrt(self.dk)
            if self.use_prior:
                logit = logit + self.beta[None, None] * prior[:, :, None]
            if mask is not None: logit = logit.masked_fill(mask[:, :, None], -1e9)   # attention-only masking (faithfulness tests)
            a = torch.softmax(logit, dim=1)                # (b,K,H) over lags
            o = torch.einsum('bkh,bkmc->bhmc', a, val)
            u = torch.einsum('mh,bhmc->bmc', G, o)
        else:
            a = torch.softmax(self.static[lags] + (prior if self.use_prior else 0), dim=1)[..., None].expand(b, K, self.H)
            u = torch.einsum('bk,bkmc->bmc', a[..., 0], val)
        u = self.Wo(u)
        sc2, sh2 = self.film_out(zt).chunk(2, -1)
        u = u * (1 + sc2[:, None]) + sh2[:, None]
        for blk in self.dec:
            u = blk(u)
        y = self.head2(F.gelu(self.head1(self.ln_out(u)))).squeeze(-1)
        if self.use_lin:
            scores = torch.einsum('bkm,mn->bkn', x, self.B) / m
            lin = torch.einsum('bkn,bkpn->bp', scores, self.Clin[lags]) + self.alpha
            y = y + lin @ self.B.T
        y = y * sd[:, None] + mu[:, None]
        if return_attn:
            return y, a, G
        return y


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    import time
    torch.manual_seed(0)
    mdl = FLOAT(48)
    b, K = 64, 6
    xl = torch.randn(b, K, 48); lags = torch.tensor([1, 2, 3, 7, 8, 14]).expand(b, K)
    pr = torch.zeros(b, K)
    cal = dict(dow=torch.randint(0, 7, (b, K)), hol=torch.randint(0, 2, (b, K)), spec=torch.zeros(b, K, dtype=torch.long), ram=torch.zeros(b, K, dtype=torch.long), doy=torch.rand(b, K))
    calt = {k: v[:, 0] for k, v in cal.items()}
    y = mdl(xl, lags, pr, cal, calt)
    print(y.shape, n_params(mdl))
    opt = torch.optim.AdamW(mdl.parameters(), 1e-3)
    t = time.time()
    for _ in range(20):
        loss = ((mdl(xl, lags, pr, cal, calt) - xl[:, 0]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    print('s/step', (time.time() - t) / 20)
