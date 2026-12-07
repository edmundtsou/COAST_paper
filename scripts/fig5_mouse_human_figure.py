"""Fig. 4, mouse against human along the PT (script keeps the old fig5 name).

  a  orthologs varying >= 2-fold along the PT by species; switch positions of the genes graded the same way in both
  b  per species on its own: tubules projected on the line from their first to last 15 % by COAST position, distance
     off that line along the species' own mid-PT direction, in line lengths
  c  the 129 mouse S2-defining genes in both species; class means per section, member genes faint
  d  SGLT2 -> SGLT1 handoff; early-PT genes against each species' start, binned means as dots (PAH: late, conserved)
  e  clinically relevant genes, grouped by function (no pathway means: no set passes FDR, and 3-9 member means are
     carried by one or two genes)

Inputs: <results-root>/paper_figures/fig5/screen (fig5_screen.py), .../fig5/mouse_human_inputs
(fig5_mouse_human_inputs.py) and coast_runs/hvm (coast_fit.py).

  python scripts/fig5_mouse_human_figure.py   # writes <results-root>/paper_figures/fig5/mouse_human/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import sparse  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig4_screen as fs  # noqa: E402

SECTIONS = ('Ctrl1A2', 'Ctrl1A4', 'HUK1_COR1', 'HUK1_MED1')
MOUSE, HUMAN = SECTIONS[:2], SECTIONS[2:]
MOUSE_C, HUMAN_C, GREY, INK = '#2C6FAC', '#C0392B', '#BDBDBD', '#222222'
COLORS = (MOUSE_C, MOUSE_C, HUMAN_C, HUMAN_C)
LS = ('-', '--', '-', '--')
PAIR_C = ('#222222', '#E08A1E')
SAME_DIR = ('early in mouse, delayed in human', 'early in both', 'early in mouse, delay unresolved', 'late in both',
            'earlier in human', 'later in human')
S2_CLASSES = ('S1 high, off at S2', 'S2 peak', 'S2 trough', 'on at S2')
D_GENES = ('Slc7a7', 'Slc7a8', 'Prodh2', 'Pah')
GROUPS = (('renin–angiotensin', ('Mme', 'Ace', 'Agt')), ('bicarbonate', ('Car4', 'Slc4a4', 'Pck1')),
          ('phosphate', ('Slc34a1', 'Slc34a3')), ('urate', ('Slc17a1', 'Slc17a3', 'Slc16a9', 'Slc22a12')),
          ('amino acid', ('Gpt', 'Ass1')), ('bile acid, organic anion', ('Slc10a2', 'Slc22a8')))
WINDOW = (0.19, 0.875)   # positions every section's curve covers
HEAT = LinearSegmentedColormap.from_list('centered', ['#234A7B', '#F9F7F1', '#AD401F'])
W_MM, H_MM = 183.0, 232.0
TICKS = [0.25, 0.5, 0.75]


def ax_at(fig, x, top, w, h):
    """Axes from the page's top-left corner, in mm."""
    return fig.add_axes([x / W_MM, 1 - (top + h) / H_MM, w / W_MM, h / H_MM])


def letter(fig, x, top, s):
    fig.text(x / W_MM, 1 - top / H_MM, s, fontsize=9, fontweight='bold', va='top', ha='left')


def header(fig, x0, x1, top, s):
    """Centred group label over a rule, as the JEFworks figures mark a shared reference."""
    fig.text((x0 + x1) / 2 / W_MM, 1 - top / H_MM, s, ha='center', va='bottom', fontsize=6)
    fig.add_artist(Line2D([x0 / W_MM, x1 / W_MM], [1 - (top + 0.6) / H_MM] * 2, color=INK, lw=0.5))


def boxed(ax, x, y, s, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=5.5, bbox=dict(fc='white', ec=INK, lw=0.4, pad=1.2,
                                                                       boxstyle='round,pad=0.25'), **kw)


def s2_band(ax, b12, b23):
    ax.axvspan(b12, b23, color='#F1F1F1', zorder=0, lw=0)


def pos_axis(ax, labels=True):
    ax.set(xlim=WINDOW, xticks=TICKS)
    ax.set_xticklabels(['0.25', '0.50', '0.75'] if labels else [])


def species_chord(root, tub, genes):
    q = ad.read_h5ad(root / 'coast_runs/hvm/02_qc/units_qc.h5ad')
    q = q[tub['tubule_id'].to_numpy()]
    C = sparse.csr_matrix(q.layers['counts'])
    lib = np.asarray(C[:, ~q.var['mt'].to_numpy(bool)].sum(1)).ravel()
    Y = np.log2(C[:, q.var_names.get_indexer(genes)].toarray().astype(np.float32) / lib[:, None] * 1e4 + 0.5)
    out = {}
    for sp, secs in (('mouse', MOUSE), ('human', HUMAN)):
        k = tub['sample'].isin(secs).to_numpy()
        X = Y[k]
        X = (X - X.mean(0)) / np.maximum(X.std(0), 0.25)
        pos, sec = tub['xq'].to_numpy()[k], tub['sample'].to_numpy()[k]
        bins = pd.DataFrame(X).groupby(pd.qcut(pos, 20, labels=False)).mean().to_numpy()
        e = bins[:3].mean(0)
        line = bins[-3:].mean(0) - e
        L2 = line @ line
        off = X - e
        prog = off @ line / L2
        bres = (bins - e) - (((bins - e) @ line) / L2)[:, None] * line
        d = bres[7:13].mean(0)
        d /= np.linalg.norm(d)
        dist = (off - prog[:, None] * line) @ d / np.sqrt(L2)
        mid = (prog >= 0.3) & (prog <= 0.7)
        lines = {}
        for s in secs:
            ks = sec == s
            m = pd.DataFrame({'x': prog[ks], 'y': dist[ks], 'q': pd.qcut(prog[ks], 12, labels=False)}).groupby('q').median()
            lines[s] = (m['x'].to_numpy(), m['y'].to_numpy())
        out[sp] = {'prog': prog, 'dist': dist, 'lines': lines, 'bend': float(dist[mid].mean()),
                   'by_section': {s: float(dist[mid & (sec == s)].mean()) for s in secs}}
    return out


def fall_switch(c, x):
    i = int(c.argmax())
    j = np.flatnonzero(c[i:] < (c.max() + c[i:].min()) / 2)
    return x[i + j[0]] if len(j) else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results-root', default=str(REPO / 'results'))
    args = p.parse_args()
    root = Path(args.results_root)
    r5 = root / 'paper_figures/fig5'
    inp = r5 / 'mouse_human_inputs'
    out = r5 / 'mouse_human'
    out.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
        'font.size': 6, 'axes.labelsize': 6, 'axes.titlesize': 6, 'xtick.labelsize': 5.5, 'ytick.labelsize': 5.5,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2,
        'ytick.major.size': 2, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.labelpad': 2,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlepad': 2, 'legend.frameon': False,
        'pdf.fonttype': 42, 'svg.fonttype': 'none'})

    info = pd.read_csv(r5 / 'screen/genes.csv', index_col='gene')
    genes = info.index[info['screened']]
    x = np.arange(WINDOW[0], WINDOW[1] + 0.001, 0.005).round(3)
    sw = pd.read_csv(inp / 'switches.csv', index_col=0)
    sw = sw[sw['class'].isin(SAME_DIR)]
    s2 = pd.read_csv(inp / 's2_genes.csv', index_col='gene')
    tub = pd.read_csv(inp / 'tubules.csv')
    handoffs = pd.read_csv(r5 / 'screen/handoffs.csv')
    ms = tub['sample'].isin(MOUSE).to_numpy()
    lab = tub['segment_class'].map({'PT-S1': 0, 'PT-S2': 1, 'PT-S3': 2}).to_numpy()
    b12, b23 = (fs.boundary(tub['xq'][ms].to_numpy(), lab[ms], k) for k in (0, 1))
    with np.load(r5 / 'screen/all_curves.npz', allow_pickle=True) as ac:
        ac_genes = pd.Index(ac['genes'])
        cols = pd.Index(ac['grid'].round(3)).get_indexer(x)
        curves = {s: np.logaddexp2(ac[f'curve|{s}'][:, cols], -1) for s in SECTIONS}
        bin_x = {s: ac[f'bin_x|{s}'] for s in SECTIONS}
        bins = {s: np.logaddexp2(ac[f'bins|{s}'], -1) for s in SECTIONS}
    fit = np.stack([curves[s][ac_genes.get_indexer(genes)] for s in SECTIONS])   # sections x genes x positions, log2
    if not np.isfinite(fit).all():
        raise ValueError('a screened gene lacks a curve over the plotted window')
    fit_sp = fit.reshape(2, 2, len(genes), -1).mean(1)
    cfit = fit - fit.mean(-1, keepdims=True)
    cfit_sp = fit_sp - fit_sp.mean(-1, keepdims=True)
    rng = np.ptp(fit, axis=-1).reshape(2, 2, -1).min(1)

    fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4), facecolor='white')

    # ------------------------------------------------------------------ a
    letter(fig, 2, 2, 'a')
    m_ok, h_ok = rng[0] >= 1, rng[1] >= 1
    counts = [int((m_ok & ~h_ok).sum()), int((m_ok & h_ok).sum()), int((~m_ok & h_ok).sum())]
    ax = ax_at(fig, 26, 6, 52, 15)
    ax.barh([2, 1, 0], counts, height=0.6, color=[MOUSE_C, GREY, HUMAN_C], lw=0)
    for yy, n in zip((2, 1, 0), counts):
        ax.text(n + 4, yy, str(n), va='center', fontsize=5.5)
    ax.set(xlim=(0, 1.2 * max(counts)), ylim=(-0.6, 2.6), yticks=[2, 1, 0])
    ax.set_yticklabels(['mouse only', 'both', 'human only'])
    ax.set_xlabel('orthologs varying ≥ 2-fold')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)

    ax = ax_at(fig, 13, 30, 65, 30)
    s2_band(ax, b12, b23)
    edges = np.linspace(0.05, 0.95, 19)
    moved = (sw['human_switch'] - sw['mouse_switch']).abs() >= 0.10
    for sign, col in ((1, 'mouse_switch'), (-1, 'human_switch')):
        base = np.zeros(len(edges) - 1)
        for grp, c in ((~moved, GREY), (moved, '#555555')):
            n, _ = np.histogram(sw.loc[grp, col], bins=edges)
            ax.bar(edges[:-1], sign * n, width=np.diff(edges) * 0.9, align='edge', bottom=sign * base, color=c, lw=0)
            base += n
    ax.axhline(0, color=INK, lw=0.5)
    top = int(np.ceil(ax.get_ylim()[1] / 5) * 5)
    ax.set(xlim=(0.05, 0.95), ylim=(-top, top), xticks=[0.2, 0.5, 0.8], yticks=[-top, 0, top])
    ax.set_yticklabels([str(top), '0', str(top)])
    ax.set_xlabel('switch position')
    ax.set_ylabel('genes')
    ax.text(0.02, 0.97, 'mouse', transform=ax.transAxes, color=MOUSE_C, va='top', fontsize=6)
    ax.text(0.02, 0.03, 'human', transform=ax.transAxes, color=HUMAN_C, va='bottom', fontsize=6)
    ax.legend(handles=[Line2D([], [], marker='s', ls='', ms=3, color='#555555', label=f'moved ≥ 0.10 ({int(moved.sum())})'),
                       Line2D([], [], marker='s', ls='', ms=3, color=GREY, label=f'within 0.10 ({int((~moved).sum())})')],
              loc='upper right', fontsize=5.5, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2)

    # ------------------------------------------------------------------ b
    letter(fig, 92, 2, 'b')
    chord = species_chord(root, tub, genes)
    for k, (sp, secs, col) in enumerate((('mouse', MOUSE, MOUSE_C), ('human', HUMAN, HUMAN_C))):
        ax = ax_at(fig, 104, 6 + k * 26, 74, 22)
        cd = chord[sp]
        ax.scatter(cd['prog'], cd['dist'], s=0.6, color=GREY, alpha=0.35, lw=0, rasterized=True)
        ax.axhline(0, color=INK, lw=0.5, ls=(0, (3, 2)))
        for s, ls in zip(secs, LS):
            ax.plot(*cd['lines'][s], color=col, lw=1.1, ls=ls)
        ax.set(xlim=(-0.3, 1.3), ylim=(-0.4, 0.85), xticks=[0, 0.5, 1], yticks=[0, 0.4, 0.8])
        ax.set_title(sp, color=col, fontsize=6)
        boxed(ax, 0.97, 0.9, f'{cd["bend"]:.2f}', ha='right', va='top')
        if k == 0:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel('progress along S1→S3 line')
    fig.text(95.5 / W_MM, 1 - 31 / H_MM, 'distance from line', rotation=90, ha='center', va='center', fontsize=6)

    # ------------------------------------------------------------------ c
    letter(fig, 2, 66, 'c')
    order, blocks = [], []
    for c in S2_CLASSES:
        g = s2.index[s2['class'] == c]
        ix = genes.get_indexer(g)
        g = g[np.argsort(x[fit_sp[0, ix].argmax(-1)])]
        order.extend(g)
        blocks.append(len(g))
    idx = genes.get_indexer(order)
    ax = ax_at(fig, 13, 73, 66, 50)
    gap, edge = 0.14, (x[1] - x[0]) / 2
    left, right = x[0] - edge, x[-1] + edge
    for i, (sp, col) in enumerate((('mouse', MOUSE_C), ('human', HUMAN_C))):
        o = i * (1 + gap)
        im = ax.imshow(cfit_sp[i, idx], extent=(o, o + 1, len(idx), 0), cmap=HEAT, vmin=-1.5, vmax=1.5, aspect='auto',
                       interpolation='nearest', rasterized=True)
        ax.text(o + 0.5, -2, sp, ha='center', va='bottom', color=col, fontsize=6)
        for b in (b12, b23):
            ax.axvline(o + (b - left) / (right - left), color=INK, lw=0.4, ls=(0, (2, 2)))
    r0 = 0
    for k, n in enumerate(blocks):
        ax.text(2 + gap + 0.04, r0 + n / 2, f'C{k + 1}', va='center', fontsize=6)
        if r0:
            ax.hlines(r0, 0, 2 + gap, color='white', lw=0.8)
        r0 += n
    loc = (np.array(TICKS) - left) / (right - left)
    ax.set(xlim=(0, 2 + gap + 0.2), ylim=(len(idx), 0), yticks=[], xticks=np.r_[loc, loc + 1 + gap])
    ax.set_xticklabels(['0.25', '0.50', '0.75'] * 2)
    ax.set_ylabel(f'{len(idx)} mouse S2-defining genes')
    ax.set_xlabel('COAST position')
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis='x', length=0)
    cax = ax_at(fig, 30, 130, 20, 1.6)
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1.5, 0, 1.5])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=5, length=1.5, pad=1)
    fig.text(29 / W_MM, 1 - 130.8 / H_MM, 'centered log₂', ha='right', va='center', fontsize=5.5)

    r0 = 0
    for k, n in enumerate(blocks):
        ax = ax_at(fig, 96 + (k % 2) * 44, 70 + (k // 2) * 31, 38, 22)
        s2_band(ax, b12, b23)
        ix = idx[r0:r0 + n]
        r0 += n
        for i, col in enumerate((MOUSE_C, HUMAN_C)):
            ax.plot(x, cfit_sp[i, ix].T, color=col, lw=0.25, alpha=0.12)
        for s in range(4):
            ax.plot(x, cfit[s, ix].mean(0), color=COLORS[s], ls=LS[s], lw=1.1)
        ax.axhline(0, color=INK, lw=0.4, ls=(0, (3, 2)))
        pos_axis(ax, k >= 2)
        ax.set(ylim=(-1.6, 1.6), yticks=[-1, 0, 1])
        ax.set_title(f'C{k + 1} (n = {n})', fontsize=6)
        if k >= 2:
            ax.set_xlabel('COAST position')
        if k % 2 == 0:
            ax.set_ylabel('centered log₂')
        else:
            ax.set_yticklabels([])

    # ------------------------------------------------------------------ d
    letter(fig, 2, 139, 'd')
    h = handoffs[(handoffs['early'] == 'Slc5a2') & (handoffs['late'] == 'Slc5a1')].iloc[0]
    ie, il = ac_genes.get_loc('Slc5a2'), ac_genes.get_loc('Slc5a1')
    fe = np.stack([curves[s][ie] for s in SECTIONS])
    fl = np.stack([curves[s][il] for s in SECTIONS])
    se, sl = np.ptp(fe, -1).max(), np.ptp(fl, -1).max()
    for c, (sp, col, secs) in enumerate((('mouse', MOUSE_C, (0, 1)), ('human', HUMAN_C, (2, 3)))):
        ax = ax_at(fig, 13 + c * 25, 144, 22, 18)
        s2_band(ax, b12, b23)
        for k in secs:
            s = SECTIONS[k]
            for gi, f, sc, pc in ((ie, fe[k], se, PAIR_C[0]), (il, fl[k], sl, PAIR_C[1])):
                ax.plot(x, (f - f.max()) / sc, color=pc, ls=LS[k], lw=1.0)
                bx, by = bin_x[s][gi], bins[s][gi]
                ok = (bx >= x[0]) & (bx <= x[-1]) & np.isfinite(by)
                ax.scatter(bx[ok], (by[ok] - f.max()) / sc, s=1.6, color=pc, alpha=0.5, lw=0)
            if np.isfinite(h[f'x_{s}']):
                ax.axvline(h[f'x_{s}'], color=INK, lw=0.5, ls=':')
        pos_axis(ax)
        ax.set(ylim=(-1.2, 0.15), yticks=[-1, 0])
        ax.set_title(sp, color=col, fontsize=6)
        if c:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('relative to peak')
    fig.legend(handles=[Line2D([], [], color=PAIR_C[0], lw=1, label='SGLT2'),
                        Line2D([], [], color=PAIR_C[1], lw=1, label='SGLT1')],
               loc='upper left', bbox_to_anchor=(61 / W_MM, 1 - 147 / H_MM), fontsize=5.5, handlelength=1.2,
               prop={'style': 'italic', 'size': 5.5})

    for k, gm in enumerate(D_GENES):
        ax = ax_at(fig, 80 + k * 26, 144, 23, 18)
        s2_band(ax, b12, b23)
        i, j = genes.get_loc(gm), ac_genes.get_loc(gm)
        for sp, (secs, col) in enumerate(((MOUSE, MOUSE_C), (HUMAN, HUMAN_C))):
            ref = fit[2 * sp:2 * sp + 2, i, 0].mean()
            for kk in (2 * sp, 2 * sp + 1):
                ax.plot(x, fit[kk, i] - ref, color=col, ls=LS[kk], lw=1.0, zorder=3)
                s = SECTIONS[kk]
                ok = (bin_x[s][j] >= x[0]) & (bin_x[s][j] <= x[-1]) & np.isfinite(bins[s][j])
                ax.scatter(bin_x[s][j][ok], bins[s][j][ok] - ref, s=1.6, color=col, alpha=0.5, lw=0, zorder=4)
        ax.axhline(0, color=INK, lw=0.4, ls=(0, (3, 2)))
        pos_axis(ax)
        ax.set(ylim=(-3.5, 0.8), yticks=[-3, -2, -1, 0])
        ax.set_title(gm.upper(), fontsize=6, style='italic')
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel('log₂ change from start')
    fig.text(100 / W_MM, 1 - 168.5 / H_MM, 'COAST position', ha='center', fontsize=6)
    fig.text(37 / W_MM, 1 - 168.5 / H_MM, 'COAST position', ha='center', fontsize=6)

    drop = fit[:, :, :12].mean(-1) - fit[:, :, -12:].mean(-1)
    prng = np.ptp(fit, axis=-1)
    falls = (prng[:2].min(0) >= 1) & (drop[:2].min(0) >= 1) & (x[fit[:2].argmax(-1)].max(0) < 0.5)
    fi = np.flatnonzero(falls)
    swm = np.array([[fall_switch(fit[k, i], x) for k in (0, 1)] for i in fi]).mean(1)
    swh = np.array([[fall_switch(fit[k, i], x) for k in (2, 3)] for i in fi]).mean(1)
    flat = prng[2:, fi].min(0) < 0.5
    early = swm < 0.5
    early_genes = {'falling_in_mouse': int(falls.sum()), 'early': int(early.sum()),
                   'early_flat_in_human': int((early & flat).sum()),
                   'early_delayed_ge_0p10': int((early & ~flat & (swh - swm >= 0.10)).sum()),
                   'early_earlier_ge_0p10': int((early & ~flat & (swh - swm <= -0.10)).sum()),
                   'early_median_switch': [round(float(np.nanmedian(v[early & ~flat])), 3) for v in (swm, swh)],
                   'late_median_shift': round(float(np.nanmedian((swh - swm)[~early & ~flat])), 3)}

    # ------------------------------------------------------------------ e
    letter(fig, 2, 175, 'e')
    rows = (GROUPS[:3], GROUPS[3:])
    for r, groups in enumerate(rows):
        top = 183 + r * 26
        k = 0
        for name, gs in groups:
            x0 = 13 + k * 21.2
            header(fig, x0 - 0.5, x0 + len(gs) * 21.2 - 3.2, top - 3.6, name)
            for gm in gs:
                ax = ax_at(fig, 13 + k * 21.2, top, 18, 15)
                s2_band(ax, b12, b23)
                i = genes.get_loc(gm)
                for s in range(4):
                    ax.plot(x, cfit[s, i], color=COLORS[s], ls=LS[s], lw=0.9)
                ax.axhline(0, color=INK, lw=0.4, ls=(0, (3, 2)))
                lim = max(1.0, np.ceil(np.abs(cfit[:, i]).max() * 2) / 2 + 0.1)
                ax.set(ylim=(-lim, lim), yticks=[-int(lim), 0, int(lim)] if lim >= 2 else [-1, 0, 1])
                pos_axis(ax, r == 1)
                ax.tick_params(labelsize=5)
                ax.set_title(gm.upper(), fontsize=5.8, style='italic', pad=1.5)
                if k == 0:
                    ax.set_ylabel('centered log₂')
                k += 1
    fig.text(97 / W_MM, 1 - 229 / H_MM, 'COAST position', ha='center', fontsize=6)
    fig.legend(handles=[Line2D([], [], color=MOUSE_C, lw=1, label='mouse'), Line2D([], [], color=HUMAN_C, lw=1, label='human'),
                        Line2D([], [], color=INK, lw=1, ls='-', label='A2 / COR1'),
                        Line2D([], [], color=INK, lw=1, ls='--', label='A4 / MED1'),
                        mpl.patches.Patch(color='#F1F1F1', label='mouse S2')],
               loc='upper right', bbox_to_anchor=(181 / W_MM, 1 - 172 / H_MM), ncol=5, fontsize=5.5,
               handlelength=1.6, columnspacing=1.0)

    fig.savefig(out / 'fig4_mouse_human.png', dpi=300)
    fig.savefig(out / 'fig4_mouse_human.pdf', dpi=600)
    plt.close(fig)
    summary = {'b12': round(b12, 4), 'b23': round(b23, 4),
               'orthologs': {'screened': int(len(genes)), 'mouse_only': counts[0], 'both': counts[1], 'human_only': counts[2]},
               'same_direction_switches': int(len(sw)), 'moved_ge_0p10': int(moved.sum()),
               'switch_classes': sw['class'].value_counts().to_dict(),
               's2_classes': dict(zip(S2_CLASSES, blocks)),
               'bend': {sp: {'species': round(v['bend'], 3), **{s: round(b, 3) for s, b in v['by_section'].items()}}
                        for sp, v in chord.items()},
               'sglt_crossings': {s: round(float(h[f'x_{s}']), 3) for s in SECTIONS},
               'early_falling_genes': early_genes}
    (out / 'fig4_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
