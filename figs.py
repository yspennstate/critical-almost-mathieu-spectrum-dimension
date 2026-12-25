"""Figures for the paper (floating point illustrations, no part of any proof).

Run:  python figs.py OUTDIR
Needs numpy, scipy, matplotlib.
"""
import sys
import numpy as np
from scipy.linalg import eigvalsh, eigh_tridiagonal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
plt.rcParams.update({"font.size": 9, "font.family": "serif",
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})


def bands(p, q):
    """Band edges of the union over the phase of the spectrum for the
    critical almost Mathieu operator with frequency p/q."""
    edges = []
    for theta, sign in ((0.0, 1.0), (0.5 / q, -1.0)):
        k = np.arange(q)
        M = np.diag(2 * np.cos(2 * np.pi * (theta + k * p / q)))
        M[k[:-1], k[:-1] + 1] = 1.0
        M[k[:-1] + 1, k[:-1]] = 1.0
        M[0, q - 1] += sign
        M[q - 1, 0] += sign
        edges.append(eigvalsh(M))
    e = np.sort(np.concatenate(edges))
    return e[0::2], e[1::2]


def bonds(y, al, N):
    return 2 * np.sin(np.pi * (y + np.arange(1, N) * al))


def windows(al, qn, d, m):
    """The intervals W_i."""
    h = (m + 2) * d
    T = 2 * np.pi * h
    lo = np.full(qn, np.inf)
    hi = np.full(qn, -np.inf)
    for z in np.linspace(-h, h, 401):
        B = np.diag(bonds(z, al, qn), 1)
        B = B + B.T
        P = np.zeros_like(B)
        P[0, 0] = P[-1, -1] = 1.0
        lo = np.minimum(lo, eigvalsh(B - 5 * T * P))
        hi = np.maximum(hi, eigvalsh(B + 5 * T * P))
    return lo, hi


def merge(lo, hi):
    res = []
    for a, b in sorted(zip(lo, hi)):
        if res and a <= res[-1][1]:
            res[-1][1] = max(res[-1][1], b)
        else:
            res.append([a, b])
    return res


def outside_length(lo, hi, win):
    tot = 0.0
    for a, b in zip(lo, hi):
        cover = sum(max(0.0, min(b, v) - max(a, u)) for u, v in win)
        tot += (b - a) - cover
    return tot


# ---- figure 1: band widths and windows, alpha = [0;3,2,200]
a = 200
p, q = 2 * a + 1, 7 * a + 3
lo, hi = bands(p, q)
al = p / q
qn, d, m = 7, 1.0 / q, 1
win = merge(*windows(al, qn, d, m))
fig, ax = plt.subplots(figsize=(6.3, 2.7))
for u, v in win:
    ax.axvspan(u, v, color="0.82", lw=0)
wid = hi - lo
ax.semilogy((lo + hi) / 2, np.maximum(wid, 1e-16), ".", ms=2.2, color="black")
ax.set_xlabel("energy $E$ (centre of the band)")
ax.set_ylabel("length of the band")
ax.set_ylim(3e-17, 3e-1)
ax.axhline(1e-13, color="black", lw=0.5, ls=":")
fig.tight_layout()
fig.savefig(out + "/fig_bands.pdf")
plt.close(fig)
ins = np.array([any(u <= (x + y) / 2 <= v for u, v in win) for x, y in zip(lo, hi)])
print("fig1 q=%d windows=%d total window length %.4f" % (q, len(win), sum(v - u for u, v in win)))
print("  bands %d, centre inside %d, outside %d" % (q, ins.sum(), q - ins.sum()))
print("  total band length %.5f, outside windows %.3e, bound 300*15^-0.5*d %.3e"
      % (wid.sum(), outside_length(lo, hi, win), 300 * 15 ** -0.5 * d))
print("  largest width outside %.3e, median width inside %.3e, outside %.3e"
      % (wid[~ins].max(), np.median(wid[ins]), np.median(wid[~ins])))

# ---- figure 2: an eigenvector with energy outside the windows
tail = (np.sqrt(5) - 1) / 2
x = 70 + tail          # alpha = [0;3,2,70,1,1,...]
x = 2 + 1 / x
x = 3 + 1 / x
al = 1 / x
qn, N, m = 7, 7 * 70 + 3, 2
d = abs(qn * al - round(qn * al))
lo_w, hi_w = windows(al, qn, d, m)
win = merge(lo_w, hi_w)
b = bonds(0.0, al, N)
ev = eigh_tridiagonal(np.zeros(N), b, eigvals_only=True)
outside = [E for E in ev if not any(u <= E <= v for u, v in win)]
print("fig2 N=%d d=%.5f eigenvalues outside W: %d of %d" % (N, d, len(outside), N))


def vector(E):
    """Solve the three-term recursion inwards from both ends and glue."""
    def run(bb):
        psi = np.zeros(N)
        psi[0] = 1.0
        psi[1] = E / bb[0]
        scale = np.zeros(N)
        for i in range(1, N - 1):
            psi[i + 1] = (E * psi[i] - bb[i - 1] * psi[i - 1]) / bb[i]
            s = abs(psi[i + 1])
            if s > 1e50:
                psi[: i + 2] /= s
                scale[: i + 2] -= np.log10(s)
        with np.errstate(divide="ignore"):
            return np.log10(np.abs(psi)) + scale
    left = run(b)
    right = run(b[::-1])[::-1]
    _, v = eigh_tridiagonal(np.zeros(N), b, select="v", select_range=(E - 1e-9, E + 1e-9))
    j = int(np.argmax(np.abs(v[:, 0])))
    peak = np.log10(abs(v[j, 0]))
    res = np.where(np.arange(N) <= j, left - left[j] + peak, right - right[j] + peak)
    return 2 * res


# take the outside eigenvalue farthest from the windows
dist = [min(min(abs(E - u), abs(E - v)) for u, v in win) for E in outside]
E = outside[int(np.argmax(dist))]
lg = vector(E)
obs_left = lg[0] - lg[m * qn]
obs_right = lg[N - 1] - lg[N - 1 - m * qn]
bound = -m * np.log10(15)
print("  E=%.6f log10 ratio left %.2f right %.2f, bound %.2f" % (E, obs_left, obs_right, bound))
fig, ax = plt.subplots(figsize=(6.3, 2.5))
ax.plot(np.arange(N), lg, color="black", lw=0.8)
for pos in (m * qn, N - 1 - m * qn):
    ax.axvline(pos, color="0.58", lw=0.6, ls="--")
ax.plot([0, N - 1], [lg[m * qn] + bound, lg[N - 1 - m * qn] + bound], "x", color="black", ms=6)
ax.set_xlabel("site $j$")
ax.set_ylabel(r"$\log_{10}|\psi(j)|^2$")
fig.tight_layout()
fig.savefig(out + "/fig_decay.pdf")
plt.close(fig)

# ---- figure 3: sum of square roots of band lengths
rows1 = []
for a in (2, 4, 8, 16, 32, 64, 128, 256):
    lo, hi = bands(2 * a + 1, 7 * a + 3)
    rows1.append((7 * a + 3, np.sqrt(np.maximum(hi - lo, 0)).sum()))
rows2 = []
F = [1, 1]
while F[-1] < 1597:
    F.append(F[-1] + F[-2])
for i, qq in enumerate(F):
    if qq >= 13:
        lo, hi = bands(F[i - 1], qq)
        rows2.append((qq, np.sqrt(np.maximum(hi - lo, 0)).sum()))
print("fig3 [0;3,2,a]:", [(q, round(float(s), 3)) for q, s in rows1])
print("fig3 golden   :", [(q, round(float(s), 3)) for q, s in rows2])
fig, ax = plt.subplots(figsize=(6.3, 2.5))
ax.semilogx(*zip(*rows1), "o-", color="black", ms=3.5, label=r"$p/q=[0;3,2,a]$, $q=7a+3$")
ax.semilogx(*zip(*rows2), "s--", color="0.55", ms=3.5, label="ratios of Fibonacci numbers")
ax.set_xlabel("$q$")
ax.set_ylabel(r"$\sum |\mathrm{band}|^{1/2}$")
ax.set_ylim(0, 3.4)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out + "/fig_sums.pdf")
plt.close(fig)


def alpha_from(quots, golden=True):
    """[0; quots, 1, 1, ...] in double precision."""
    x = (1 + np.sqrt(5)) / 2 if golden else 0.0
    for c in reversed(quots):
        x = c + 1 / x
    return 1 / x


def dist_int(x):
    return np.abs(x - np.round(x))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out + "/" + name)
    plt.close(fig)


# ---- figure 4: spectra for all rational p/q with q <= 40
from math import gcd
fig, ax = plt.subplots(figsize=(6.3, 3.3))
count = 0
for q in range(2, 41):
    for p in range(1, q):
        if gcd(p, q) == 1:
            lo, hi = bands(p, q)
            ax.hlines([p / q] * len(lo), lo, hi, color="black", lw=0.55)
            count += 1
ax.set_xlabel("energy $E$")
ax.set_ylabel("frequency $p/q$")
ax.set_xlim(-4.1, 4.1)
ax.set_ylim(0, 1)
save(fig, "fig_butterfly.pdf")
print("fig4 rationals", count)

# ---- figure 5: the proved upper bounds as functions of mu
mu = np.linspace(2, 10, 400)
fig, ax = plt.subplots(figsize=(6.3, 2.4))
ax.plot(mu, 1 / mu, color="black", lw=1.6, label=r"$\dim_{\rm H}\leq 1/\mu$ (Theorem 1.1)")
ax.plot(mu, 0.5 + 0 * mu, color="black", lw=0.9, ls="--", label=r"$\dim_{\rm H}\leq 1/2$ (earlier)")
ax.plot(mu, 1 - 1 / mu, color="0.5", lw=1.2, ls="-.", label=r"packing, upper box $\leq 1-1/\mu$ (earlier)")
ax.set_xlabel(r"irrationality exponent $\mu$")
ax.set_ylabel("upper bound for the dimension")
ax.set_xlim(2, 10)
ax.set_ylim(0, 1.5)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(frameon=False, loc="upper center")
save(fig, "fig_bounds.pdf")

# ---- figure 6: first return times to the arc J
al = alpha_from([3, 2, 4])
qn, qn1 = 7, 4 * 7 + 3
pn, pn1 = round(qn * al), round(qn1 * al)
th, th1 = qn * al - pn, qn1 * al - pn1
dn, dn1 = abs(th), abs(th1)
left, right = (-dn, dn1) if th > 0 else (-dn1, dn)
xs = left + (right - left) * (np.arange(2000) + 0.5) / 2000
ret = []
for x in xs:
    k = 1
    while not (left <= (x + k * al - left) % 1.0 + left < right):
        k += 1
    ret.append(k)
ret = np.array(ret)
print("fig6 return values", sorted(set(ret.tolist())), "integral", float(ret.mean() * (right - left)),
      "share of q_n", float((ret == qn).mean()), "d_{n+1}/|J|", dn1 / (dn + dn1))
fig, ax = plt.subplots(figsize=(6.3, 2.0))
for val in (qn, qn1):
    ax.plot(xs[ret == val], ret[ret == val], ".", ms=2.5, color="black")
    mid = xs[ret == val].mean()
    ax.annotate(r"$q_n=%d$" % val if val == qn else r"$q_{n+1}=%d$" % val, (mid, val),
                textcoords="offset points", xytext=(0, 6), ha="center")
ax.axvline(0, color="0.58", lw=0.6, ls=":")
ax.set_xlabel("starting point $x$ in $J$")
ax.set_ylabel("first return time")
ax.set_ylim(0, 40)
save(fig, "fig_returns.pdf")

# ---- figure 7: bonds and the places where the chain is cut
al = alpha_from([3, 2, 10])
qn, qn1 = 7, 10 * 7 + 3
dn, dn1 = dist_int(qn * al), dist_int(qn1 * al)
rho = (dn + dn1) / 2
k = np.arange(1, 241)
bk = 2 * np.abs(np.sin(np.pi * k * al))
x = (k * al + 0.5) % 1.0 - 0.5
cut = (x >= -rho) & (x < rho)
pos = np.concatenate([[0], k[cut]])
print("fig7 block lengths", sorted(set(np.diff(pos).tolist())), "cuts", int(cut.sum()))
fig, ax = plt.subplots(figsize=(6.3, 2.4))
ax.vlines(k[~cut], 3e-4, bk[~cut], color="0.58", lw=0.7)
ax.semilogy(k[cut], bk[cut], "o", ms=4, color="black", label="cut bonds")
ax.axhline(2 * np.pi * rho, color="black", lw=0.6, ls="--", label=r"$2\pi\rho$")
ax.set_yscale("log")
ax.set_ylim(3e-3, 20)
ax.set_xlim(0, 241)
ax.set_xlabel("bond $k$")
ax.set_ylabel(r"$|b_k|$")
ax.legend(frameon=False, loc="upper right", ncol=2)
save(fig, "fig_bonds.pdf")

# ---- figure 8: total variation of the eigenvalues of a long block
rows = []
for a in (3, 6, 12, 24, 48, 96):
    al = alpha_from([3, 2, a])
    qn, N = 7, a * 7 + 3
    dn, dn1 = dist_int(qn * al), dist_int(N * al)
    rho = (dn + dn1) / 2
    ys = np.linspace(-rho, rho, 41)
    ev = np.array([eigh_tridiagonal(np.zeros(N), bonds(y, al, N), eigvals_only=True) for y in ys])
    tv = np.abs(np.diff(ev, axis=0)).sum() / (2 * rho)
    rows.append((N, tv))
print("fig8 (N, variation/2rho):", [(n, round(float(v), 2)) for n, v in rows])
Ns = np.array([r[0] for r in rows])
fig, ax = plt.subplots(figsize=(6.3, 2.4))
ax.loglog(Ns, [r[1] for r in rows], "o-", color="black", ms=3.5, label="computed")
ax.loglog(Ns, 46 * np.sqrt(2) + 0 * Ns, "--", color="black", lw=0.9, label=r"Corollary 4.4: $46\sqrt{2}$")
ax.loglog(Ns, 4 * np.pi * Ns, "-.", color="0.55", lw=1.0, label=r"term by term: $4\pi N$")
ax.set_xlabel("length $N$ of the block")
ax.set_ylabel("variation per unit of phase")
ax.set_ylim(0.5, 3e5)
ax.legend(frameon=False, ncol=3, loc="upper center")
save(fig, "fig_variation.pdf")

# ---- figure 9: schematic of the long block in the decay lemma
from matplotlib.patches import Rectangle
fig, ax = plt.subplots(figsize=(6.3, 1.5))
ax.set_xlim(0, 100)
ax.set_ylim(0, 10)
ax.axis("off")
ax.plot([0, 100], [5, 5], color="black", lw=0.8)
w = 11
starts = [0, w, 2 * w, 100 - 3 * w, 100 - 2 * w, 100 - w]
names = [r"$Q_1$", r"$Q_2$", r"$Q_3$", r"$Q_3'$", r"$Q_2'$", r"$Q_1'$"]
for s0, nm in zip(starts, names):
    ax.add_patch(Rectangle((s0 + 0.35, 3.6), w - 0.7, 2.8, fill=True, fc="0.88", ec="black", lw=0.8, zorder=3))
    ax.text(s0 + w / 2, 5, nm, ha="center", va="center", zorder=4)
ax.text(50, 6.1, r"$\cdots$", ha="center")
ax.annotate("", xy=(w - 0.3, 7.3), xytext=(0.3, 7.3), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(w / 2, 7.9, r"$q_n$ sites", ha="center")
ax.annotate("", xy=(99.8, 2.4), xytext=(0.2, 2.4), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(50, 1.0, r"one long block of $q_{n+1}$ sites; $m$ sub-blocks at each end (drawn: $m=3$)", ha="center")
for s0 in (w, 2 * w, 3 * w):
    ax.annotate("", xy=(s0, 5.1), xytext=(s0, 8.9), arrowprops=dict(arrowstyle="->", lw=0.6))
ax.text(2 * w, 9.2, "joining bonds, at most $T$", ha="center")
save(fig, "fig_blocks.pdf")

# ---- figure 10: the two terms of the bound in the proof of part (b)
ms = np.arange(1, 41)
fig, ax = plt.subplots(figsize=(6.3, 2.4))
for a, st, col, mk in ((1e3, "-", "0.55", "^"), (1e6, "--", "black", "s"), (1e9, "-", "black", "o")):
    val = np.sqrt(800 * (ms + 2) / a) + np.sqrt(600) * 15.0 ** (-ms / 4)
    ax.semilogy(ms, val, st, color=col, lw=1.0, label=r"$a=10^{%d}$" % round(np.log10(a)))
    m0 = int(np.ceil(np.log(a)))
    ax.semilogy([m0], [val[m0 - 1]], mk, color=col, ms=5)
    print("fig10 a=%g m=%d value %.4f, best m=%d value %.4f" % (a, m0, val[m0 - 1], ms[np.argmin(val)], val.min()))
ax.set_xlabel("number $m$ of sub-blocks")
ax.set_ylabel(r"bound for $\sum |J|^{1/2}$")
ax.legend(frameon=False, ncol=3)
save(fig, "fig_tradeoff.pdf")
