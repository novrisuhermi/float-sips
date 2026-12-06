"""SAFE: Statistically Anchored Functional Experts.

The network starts from a closed-form statistical anchor (the screened functional expert) and learns a gated,
calendar-routed correction from functional tokens of the anchor and of the screened lag curves (short and long range):
  tokens  -> FiLM(lag, calendar) -> functional integral-operator encoder (FLOAT blocks)
          -> calendar-queried time-of-day attention over tokens -> calendar FiLM -> functional decoder
          -> mixture of correction experts routed by the target-day calendar
  output  = anchor + g(t, c) * correction * scale,   with quantile offsets for a central prediction interval.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F
from float_model import OpBlock, CalEmb, bspline_basis


class SAFE(nn.Module):
    def __init__(self, m, c=32, nb=12, rank=8, heads=4, n_enc=2, n_dec=1, n_exp=4, drop=0.1, n_tf=3, ncf=28,
                 use_anchor_token=True, use_moe=True, use_gate=True, use_attn=True):
        super().__init__()
        self.m, self.c, self.H, self.E = m, c, heads, (n_exp if use_moe else 1)
        self.use_anchor_token, self.use_gate, self.use_attn = use_anchor_token, use_gate, use_attn
        B = torch.tensor(bspline_basis(m, nb), dtype=torch.float32); self.register_buffer('B', B)
        t = (torch.arange(m) + 0.5) / m
        self.register_buffer('tf', torch.cat([torch.stack([torch.sin(2 * math.pi * k * t), torch.cos(2 * math.pi * k * t)], -1) for k in range(1, n_tf + 1)], -1))
        self.lift = nn.Linear(1 + 2 * n_tf, c); self.cal = CalEmb(c)
        self.lag_mod = nn.Embedding(7, c); self.lag_cat = nn.Embedding(5, c)    # 0 anchor, 1: 1-6 d, 2: 7-13 d, 3: 14-21 d, 4: long range
        self.film_in = nn.Linear(c, 2 * c)
        self.enc = nn.ModuleList([OpBlock(c, B, rank, drop, True) for _ in range(n_enc)])
        cen = torch.linspace(0, 1, nb); hc = (torch.arange(heads) + 0.5) / heads
        self.Cg = nn.Parameter(-((cen[:, None] - hc[None]) ** 2) / (2 * 0.12 ** 2))          # time-of-day weights g_h(t)
        self.q0 = nn.Parameter(torch.zeros(c)); self.Wq = nn.Parameter(torch.randn(heads, c, c) / math.sqrt(c))
        self.Wk = nn.Parameter(torch.randn(heads, 2 * c, c) / math.sqrt(2 * c)); self.beta = nn.Parameter(torch.ones(heads))
        self.Wv = nn.Linear(c, c); self.Wo = nn.Linear(c, c); self.film_out = nn.Linear(c, 2 * c)
        self.dec = nn.ModuleList([OpBlock(c, B, rank, drop, True) for _ in range(n_dec)]); self.ln = nn.LayerNorm(c)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(c, c), nn.GELU(), nn.Linear(c, 3)) for _ in range(self.E)])
        for e in self.experts: nn.init.zeros_(e[2].weight); nn.init.zeros_(e[2].bias)
        self.router = nn.Linear(c, self.E)
        self.gateA = nn.Parameter(torch.zeros(nb, ncf + 1))

    def gates(self):
        return torch.softmax(self.B @ self.Cg, -1)

    def forward(self, xl, lags, prior, anchor, cal_l, cal_t, kx):
        b, K, m = xl.shape
        mu = xl.mean((1, 2)); sd = xl.std((1, 2)) + 1e-3
        cat_ = torch.where(lags > 21, 4, torch.where(lags >= 14, 3, torch.where(lags >= 7, 2, 1)))
        z = self.lag_mod(lags % 7) + self.lag_cat(cat_) + self.cal(cal_l)
        tok, pr = xl, prior
        if self.use_anchor_token:
            za = self.lag_cat(torch.zeros(b, 1, dtype=torch.long)) + self.cal({k: v[:, None] for k, v in cal_t.items()})
            tok = torch.cat([anchor[:, None], xl], 1); z = torch.cat([za, z], 1); pr = torch.cat([torch.zeros(b, 1), prior], 1)
        Kt = tok.shape[1]; x = (tok - mu[:, None, None]) / sd[:, None, None]
        v = self.lift(torch.cat([x[..., None], self.tf.expand(b, Kt, m, -1)], -1))
        sc, sh = self.film_in(z).chunk(2, -1); v = v * (1 + sc[:, :, None]) + sh[:, :, None]
        for blk in self.enc: v = blk(v)
        G = self.gates(); zt = self.cal(cal_t)
        if self.use_attn:
            rho = G / G.sum(0, keepdim=True); s = torch.einsum('bkmc,mh->bkhc', v, rho)
            q = torch.einsum('bc,hcd->bhd', zt + self.q0, self.Wq)
            kk = torch.einsum('bkhc,hcd->bkhd', torch.cat([s, z[:, :, None].expand(b, Kt, self.H, self.c)], -1), self.Wk)
            a = torch.softmax(torch.einsum('bhd,bkhd->bkh', q, kk) / math.sqrt(self.c) + self.beta[None, None] * pr[:, :, None], 1)
        else:
            a = torch.softmax(pr, 1)[..., None].expand(b, Kt, self.H)
        u = self.Wo(torch.einsum('bkh,bkmc,mh->bmc', a, self.Wv(v), G))
        sc2, sh2 = self.film_out(zt).chunk(2, -1); u = (u * (1 + sc2[:, None]) + sh2[:, None])[:, None]
        for blk in self.dec: u = blk(u)
        h = self.ln(u[:, 0])
        o = torch.stack([e(h) for e in self.experts], 1)                 # (b, E, m, 3)
        w = torch.softmax(self.router(zt), -1)                             # calendar routing
        o = torch.einsum('be,bemq->bmq', w, o)
        g = torch.sigmoid(torch.einsum('mn,np,bp->bm', self.B, self.gateA, torch.cat([torch.ones(b, 1), kx], 1))) if self.use_gate else torch.ones(b, m)
        mean = anchor + g * o[..., 0] * sd[:, None]
        lo = mean - F.softplus(o[..., 1] + 0.5) * sd[:, None]; hi = mean + F.softplus(o[..., 2] + 0.5) * sd[:, None]
        return mean, lo, hi, dict(attn=a, route=w, gate=g)


def pinball(q, y, tau):
    d = y - q; return torch.maximum(tau * d, (tau - 1) * d).mean()


def safe_loss(mean, lo, hi, y, lam=0.5):
    return ((mean - y) ** 2).mean() + lam * (pinball(lo, y, 0.1) + pinball(hi, y, 0.9))
