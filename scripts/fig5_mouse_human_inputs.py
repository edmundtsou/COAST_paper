"""Gene and tubule tables behind the mouse-human figure (Fig. 4), from the Fig. 4 screen (fig5_screen.py) and the COAST
hvm run; ported from the exploratory scripts of 2026-11-21 with their thresholds unchanged.

  switches   genes varying >= 0.75 log2 from early (x 0.08-0.20) to late (x 0.80-0.96) PT with the same sign in both
             mice, S2 peaks excluded; switch = where the min-max scaled curve first crosses half-way in the mouse
             direction; human class from the early-to-late change in each human section (same / reversed / flat)
  s2_genes   the mouse S2-defining genes: S2 peak or trough in both mice (segment means of the binned counts against
             2,000 within-gene bin permutations, p <= 0.01 and >= 0.25 log2), plus the earliest rising and earliest
             falling of six Ward clusters of the scaled mouse shape of every gene varying >= 2-fold in both mice
  tubules    PT units of the hvm run on the pooled-mouse quantile axis

  python scripts/fig5_mouse_human_inputs.py   # writes <results-root>/paper_figures/fig5/mouse_human_inputs/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig4_screen as fs  # noqa: E402

SECTIONS = ('Ctrl1A2', 'Ctrl1A4', 'HUK1_COR1', 'HUK1_MED1')
MOUSE, HUMAN = SECTIONS[:2], SECTIONS[2:]
GRADE, HUMAN_GRADE, FLAT, SHIFT, EARLY_CUT = 0.75, 0.5, 0.25, 0.15, 0.5
ALPHA, EFFECT, NPERM = 0.01, 0.25, 2000


def screen_curves(screen: Path):
    """log2(rate + 0.5) curves of the screened genes on the grid where every section's curve is defined."""
    info = pd.read_csv(screen / 'genes.csv', index_col=0)
    with np.load(screen / 'all_curves.npz', allow_pickle=True) as z:
        names, grid = np.asarray(z['genes']).astype(str), z['grid']
        curves = {m: {part: z[f'{part}|{m}'] for part in ('curve', 'bins', 'bin_x')} for m in SECTIONS}
    keep = info['screened'].reindex(names).fillna(False).to_numpy(bool)
    on = np.all([np.isfinite(curves[m]['curve'][keep]).all(0) for m in SECTIONS], 0)
    fl = lambda v: np.log2(2 ** v.astype(float) + 0.5)  # noqa: E731
    L = {m: fl(curves[m]['curve'][keep][:, on]) for m in SECTIONS}
    B = {m: fl(curves[m]['bins'][keep]) for m in SECTIONS}
    BX = {m: curves[m]['bin_x'][keep].astype(float) for m in SECTIONS}
    b12, b23 = info[['b12', 'b23']].median()
    return names[keep], grid[on], L, B, BX, float(b12), float(b23)


def halfway(L, g, rising):
    s = (L - L.min(1, keepdims=True)) / np.ptp(L, 1, keepdims=True)
    s = np.where(rising[:, None], s, 1 - s)
    return g[np.argmax(s >= 0.5, axis=1)]


def switches(gn, g, L, b12, b23):
    e, l, s2w = (g >= 0.08) & (g <= 0.2), (g >= 0.8) & (g <= 0.96), (g >= b12) & (g <= b23)
    D = pd.DataFrame({m: L[m][:, l].mean(1) - L[m][:, e].mean(1) for m in SECTIONS}, index=gn)
    PK = pd.DataFrame({m: L[m][:, s2w].max(1) - np.maximum(L[m][:, e].mean(1), L[m][:, l].mean(1)) for m in SECTIONS},
                      index=gn)
    up = (D[list(MOUSE)].mean(1) > 0).to_numpy()
    SW = pd.DataFrame({m: halfway(L[m], g, up) for m in SECTIONS}, index=gn)
    SWo = pd.DataFrame({m: halfway(L[m], g, ~up) for m in SECTIONS}, index=gn)
    sg = np.sign(D)
    graded = (D[list(MOUSE)].abs().min(1) >= GRADE) & (sg[MOUSE[0]] == sg[MOUSE[1]])
    G = gn[(graded & ~(PK[list(MOUSE)] >= 0.5).all(1)).to_numpy()]
    d = D.loc[G]
    ms = np.sign(d[list(MOUSE)].mean(1))
    same = {m: (np.sign(d[m]) == ms) & (d[m].abs() >= HUMAN_GRADE) for m in HUMAN}
    rev = {m: (np.sign(d[m]) != ms) & (d[m].abs() >= HUMAN_GRADE) for m in HUMAN}
    flat = {m: d[m].abs() < FLAT for m in HUMAN}
    pm, ph = SW.loc[G, list(MOUSE)].mean(1), SW.loc[G, list(HUMAN)].mean(1)
    H, M = SW.loc[G, list(HUMAN)], SW.loc[G, list(MOUSE)]
    cls = pd.Series('human weak / mixed', index=G)
    cons = same[HUMAN[0]] & same[HUMAN[1]]
    cls[rev[HUMAN[0]] & rev[HUMAN[1]]] = 'reversed'
    cls[flat[HUMAN[0]] & flat[HUMAN[1]]] = 'flat in human'
    cls[(same[HUMAN[0]] & rev[HUMAN[1]]) | (rev[HUMAN[0]] & same[HUMAN[1]])] = 'human sections disagree'
    early = pm < EARLY_CUT
    later = (H.min(1) - M.max(1)) >= SHIFT
    earlier = (M.min(1) - H.max(1)) >= SHIFT
    cls[cons & early & later] = 'early in mouse, delayed in human'
    cls[cons & early & ~later & (ph - pm < SHIFT)] = 'early in both'
    cls[cons & early & ~later & (ph - pm >= SHIFT)] = 'early in mouse, delay unresolved'
    cls[cons & ~early & ~earlier & ~later] = 'late in both'
    cls[cons & ~early & earlier] = 'earlier in human'
    cls[cons & ~early & later] = 'later in human'
    return pd.DataFrame({'class': cls, 'mouse_switch': pm.round(3), 'human_switch': ph.round(3),
                         'human_switch_reversed_sense': SWo.loc[G, list(HUMAN)].mean(1).round(3),
                         **{f'sw_{m}': SW.loc[G, m] for m in SECTIONS}, **{f'D_{m}': d[m].round(2) for m in SECTIONS},
                         'rising_in_mouse': up[np.isin(gn, G)]})


def s2_genes(gn, g, L, B, BX, b12, b23):
    rng = np.random.default_rng(1)

    def seg(Bm, BXm):
        k1, k2, k3 = BXm < b12, (BXm >= b12) & (BXm < b23), BXm >= b23
        mean = lambda k: np.nansum(np.where(k, Bm, 0), 1) / k.sum(1)  # noqa: E731
        a, b, c = mean(k1), mean(k2), mean(k3)
        return b - np.maximum(a, c), np.minimum(a, c) - b

    calls = {}
    for kind in ('peak', 'trough'):
        calls[kind] = np.ones(len(gn), bool)
    for m in SECTIONS:  # human sections run too, keeping the random stream of the original
        pk, tr = seg(B[m], BX[m])
        ge_p, ge_t = np.ones(len(gn)), np.ones(len(gn))
        for _ in range(NPERM):
            perm = np.argsort(rng.random(B[m].shape), axis=1)
            pp, tt = seg(np.take_along_axis(B[m], perm, 1), BX[m])
            ge_p += pp >= pk
            ge_t += tt >= tr
        if m in MOUSE:
            calls['peak'] &= (ge_p / (NPERM + 1) <= ALPHA) & (pk >= EFFECT)
            calls['trough'] &= (ge_t / (NPERM + 1) <= ALPHA) & (tr >= EFFECT)
    var = np.all([np.ptp(L[m], 1) >= 1 for m in MOUSE], 0)
    Sm = np.mean([(L[m][var] - L[m][var].min(1, keepdims=True)) / np.ptp(L[m][var], 1, keepdims=True) for m in MOUSE], 0)
    cl = fcluster(linkage(Sm, 'ward'), 6, 'maxclust')
    e, l = (g >= 0.08) & (g <= 0.2), (g >= 0.8) & (g <= 0.96)
    shape = {}
    for c in np.unique(cl):
        mean = Sm[cl == c].mean(0)
        rising = mean[l].mean() > mean[e].mean()
        peak = (b12 <= g[mean.argmax()] <= b23) and mean[e].mean() < 0.6 and mean[l].mean() < 0.6
        sw = np.median(halfway(Sm[cl == c], g, np.full((cl == c).sum(), rising)))
        shape[c] = ('peak' if peak else 'rising' if rising else 'falling', sw)
    first = {kind: min((c for c in shape if shape[c][0] == kind), key=lambda c: shape[c][1]) for kind in ('rising', 'falling')}
    cls = pd.Series('', index=gn)
    cls[gn[var][cl == first['falling']]] = 'S1 high, off at S2'
    cls[gn[var][cl == first['rising']]] = 'on at S2'
    cls[gn[calls['trough']]] = 'S2 trough'
    cls[gn[calls['peak']]] = 'S2 peak'
    return pd.DataFrame({'class': cls[cls != '']}).rename_axis('gene')


def tubules(root: Path) -> pd.DataFrame:
    ps = pd.read_parquet(root / 'coast_runs/hvm/04_pseudospace/pseudospace.parquet')
    pt = ps[ps['coarse_class'] == 'PT'].copy()
    t = pt['pseudospace'].to_numpy(float)
    pt['xq'] = fs.quantile_axis(t, pt['sample'].astype(str).isin(MOUSE).to_numpy())
    return pt.rename_axis('tubule_id').reset_index()[['tubule_id', 'sample', 'segment_class', 'pseudospace', 'xq']]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results-root', default=str(REPO / 'results'))
    p.add_argument('--screen', default='paper_figures/fig5/screen', help='relative to the results root')
    p.add_argument('--out', default='paper_figures/fig5/mouse_human_inputs', help='relative to the results root')
    args = p.parse_args()
    root = Path(args.results_root)
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    gn, g, L, B, BX, b12, b23 = screen_curves(root / args.screen)
    sw = switches(gn, g, L, b12, b23)
    sw.to_csv(out / 'switches.csv')
    s2 = s2_genes(gn, g, L, B, BX, b12, b23)
    s2.to_csv(out / 's2_genes.csv')
    tubules(root).to_csv(out / 'tubules.csv', index=False)
    print(sw['class'].value_counts().to_string())
    print(s2['class'].value_counts().to_string())


if __name__ == '__main__':
    main()
