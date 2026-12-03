"""
program_proportions.py — what share of each cell type's cells express each program, by disease state.

Follow-up to the November meeting: instead of asking only whether a program's MEAN score differs
between disease states, ask how many cells of a cell type express it ("dominance, not presence").

For each of the 57 distinct programs (scored on the union of its member detections' genes):
  1. score every cell, lane by lane (sc_ids.units; same score as everywhere else)
  2. per donor and cell type: cells, mean score, and cells with a score above each cutoff in CUTOFFS
     (a donor x cell type x lane needs >= 20 cells, then lanes are pooled; same rule as the disease tests)
  3. compare disease states across donors, only where both states share lanes:
       blood  Healthy vs PSO in runs 02-05, PSO vs PsA in runs 06-07
       skin   NS vs PP, NS vs PN, and PN vs PP paired within donor
     Mann-Whitney (paired Wilcoxon for PN vs PP), Benjamini-Hochberg within comparison and measure.

THE CUTOFF is on a cell's program score (mean log-expression of the program's genes minus matched
control genes). It is not an IDS value: IDS is computed between genes when programs are found, the
score is computed per cell afterwards. Six cutoffs (CUTOFFS) are carried side by side, so the chosen
one (0.2) can be seen against the values around it.

BLOOD, THREE STATES. No lane holds healthy and PsA donors together, so the three states cannot go in
one fair comparison. The three-state barplot therefore shows two pairs, each inside its own lanes:
healthy and psoriasis in runs 02-05, psoriasis and PsA in runs 06-07. The two psoriasis bars are the
same disease in different runs, which shows how much of a gap comes from the runs alone.

RANDOM GENE SETS. Every step is repeated on random gene sets (N_RANDOM per program, same number of genes,
drawn from genes of matched expression level). They answer two questions the programs alone cannot:
how many cells "express" a set of unrelated genes at each cutoff, and how many disease differences a
set of unrelated genes shows. A program result only means something where it exceeds that.

  python scripts/05_cell_proportions/program_proportions.py            # checkpointed; re-run until "done"

Writes results/05_cell_proportions/:
  donor_proportions.csv.gz    comparison, cell type, donor, disease, program: cells, mean score, share at each cutoff
  proportion_tests.csv        every test: group means, difference, p, adjusted p, for mean score and each cutoff
  summary.csv                 per comparison and measure: tests, significant, significant with a difference >= MIN_DIFF,
                              for the 57 programs and for the random gene sets
  random_shares.csv           tissue x cell type: share of cells expressing a random gene set, at each cutoff
  celltype_shares.csv         tissue x program x cell type: share of cells expressing, all donors pooled
  bars_<comparison>.pdf       grouped barplots, one page per cell type, one row per cutoff
  bars_blood_Healthy_PSO_PSA.pdf   the three blood states together (two pairs, see above)
  blood_three_states.csv      per cell type and cutoff: size of the healthy-psoriasis gap, the psoriasis-PsA gap,
                              and the gap between the two psoriasis groups (runs only)
  cutoffs.csv                 per tissue and cutoff: how many programs are in no / one / several / every cell type,
                              and how many cells "express" a random gene set
  heatmap_<tissue>.png        program x cell type share, one panel per cutoff
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "04_method_checks"))
from sc_ids import paths, units                                               # noqa: E402
from sc_ids.lineage import LINEAGE                                           # noqa: E402
from disease_tests import bh, lanes                                           # noqa: E402

OUT = os.path.join(paths.RESULTS, "05_cell_proportions")
CUTOFFS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)       # 0.2 is the one used; the others bracket it
MIN_CELLS = 20
LEVEL_CUTOFF, MIN_EXPRESSING = 0.2, 10          # level = mean score of a donor's cells above 0.2, needs >= 10 such cells
N_RANDOM = 5
MIN_DIFF = {"mean_score": 0.2, **{f"share_{c:g}": 0.10 for c in CUTOFFS}, "level": 0.2}   # smallest difference called a change
SHARES = [f"share_{c:g}" for c in CUTOFFS]
MEASURES = list(MIN_DIFF)
PLAN = [  # tissue, lanes label, lanes kept, state a, state b, paired
    ("blood", "runs 02-05 (16 lanes)", lanes(2, 3, 4, 5), "Healthy", "PSO", False),
    ("blood", "runs 06-07 (8 lanes)", lanes(6, 7), "PSO", "PSA", False),
    ("skin", "all samples", None, "NS", "PP", False),
    ("skin", "all samples", None, "NS", "PN", False),
    ("skin", "donors with both", None, "PN", "PP", True),
]
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
COLOR = {"Healthy": "#2a78d6", "NS": "#2a78d6", "PSO": "#eb6834", "PP": "#eb6834", "PSA": "#1baf7a", "PN": "#1baf7a"}
NAME = {"Healthy": "Healthy", "PSO": "Psoriasis", "PSA": "PsA", "NS": "Healthy skin (NS)", "PN": "Non-lesional (PN)", "PP": "Lesional (PP)"}


def programs():
    d = pd.read_csv(os.path.join(paths.CATALOGUE, "distinct_programs.csv"))
    return {r.program_no: [g.strip() for g in r.genes.split(",")] for r in d.itertuples()}, d


def random_sets(tissue, progs, n=N_RANDOM, seed=0):
    """n random gene sets per program: same size, drawn from that program's own matched control genes."""
    g = np.array(units.genes(tissue))
    mean, _ = units.gene_means(tissue, units.stage_units(tissue, "all"),
                               cache=os.path.join(units.WORK, "scores", f"proportions_{tissue}", "_gene_means.npz"))
    rng = np.random.default_rng(seed)
    return {f"{pid}|r{r}": list(g[rng.choice(ci, size=len(gi), replace=False)])
            for pid, (gi, ci) in units.control_sets(g, mean, progs).items() for r in range(n)}


def score(tissue, progs, budget, t0, tag=""):
    """Per lane x donor x subtype x disease: cells, summed score and cells above each cutoff, for every program."""
    us = units.stage_units(tissue, "all")
    tmp = os.path.join(units.WORK, "scores", f"proportions_{tissue}"); os.makedirs(tmp + tag, exist_ok=True)
    mean, _ = units.gene_means(tissue, us, cache=os.path.join(tmp, "_gene_means.npz"))
    ctrl = units.control_sets(units.genes(tissue), mean, progs)
    tmp += tag + "_cut" + "-".join(f"{c:g}" for c in CUTOFFS) + f"_lvl{LEVEL_CUTOFF:g}"   # parts hold exactly these counts
    os.makedirs(tmp, exist_ok=True)
    parts = []
    for u in us:
        f = os.path.join(tmp, f"{u}.pkl")
        if not os.path.exists(f):
            if time.time() - t0 > budget:
                return None
            a = units.read_unit(tissue, u)
            S, ids = units.score_matrix(units.lognorm(a.X), ctrl)
            o = a.obs
            code, grp = pd.factorize(pd.MultiIndex.from_arrays([o["donor"].astype(str), o["subtype"].astype(str), o["disease_fine"].astype(str)]))
            M = sp.csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(len(grp), len(code)))
            idx = pd.MultiIndex.from_tuples(list(grp), names=["donor", "subtype", "disease"])
            cols = {"sum": pd.DataFrame(M @ S, index=idx, columns=ids).stack()}
            for c in CUTOFFS:
                cols[f"k_{c:g}"] = pd.DataFrame(M @ (S > c).astype(float), index=idx, columns=ids).stack()
            cols["s_expr"] = pd.DataFrame(M @ (S * (S > LEVEL_CUTOFF)), index=idx, columns=ids).stack()     # summed score of expressing cells
            L = pd.concat(cols, axis=1); L.index.names = ["donor", "subtype", "disease", "program_id"]
            L["n"] = np.repeat(np.asarray(M.sum(axis=1)).ravel(), len(ids))
            L = L.reset_index(); L.insert(0, "unit", u)
            L.to_pickle(f + ".tmp"); os.replace(f + ".tmp", f)
        parts.append(pd.read_pickle(f))
    return pd.concat(parts, ignore_index=True)


def donor_table(L, keep):
    """One row per donor x cell type x disease x program, lanes pooled (>= MIN_CELLS cells per lane first)."""
    L = L if keep is None else L[L.unit.isin(keep)]
    L = L.assign(group=L.subtype.map(LINEAGE).fillna("Other"))
    L = L[L.group != "Other"]
    val = ["n", "sum", "s_expr"] + [f"k_{c:g}" for c in CUTOFFS]
    a = L.groupby(["unit", "donor", "group", "disease", "program_id"], observed=True)[val].sum()
    a = a[a.n >= MIN_CELLS]
    D = a.groupby(["donor", "group", "disease", "program_id"], observed=True).sum().reset_index()
    D["mean_score"] = D["sum"] / D.n
    for c in CUTOFFS:
        D[f"share_{c:g}"] = D[f"k_{c:g}"] / D.n
    k = D[f"k_{LEVEL_CUTOFF:g}"]
    D["level"] = (D.s_expr / k).where(k >= MIN_EXPRESSING)          # mean score of the expressing cells; blank if too few
    return D.rename(columns={"n": "n_cells"})[["donor", "group", "disease", "program_id", "n_cells"] + MEASURES]


def draw_bars(pdf, title, series, stars, ids, foot, rows=None):
    """One page: a row per cutoff, programs on the x-axis, one bar per series.
    series = [(legend label, colour, hatch, donor table of one cell type and disease state)]
    stars  = {measure: [(x offset, boolean per program)]}"""
    import matplotlib.pyplot as plt
    # one row per measure: (measure, scale, y label, y max or None, row title)
    rows = rows or [(f"share_{c:g}", 100, "Cells expressing, per 100", 108,
                     f"Expressing = cell score above {c:g}" + ("   (the cutoff in use)" if c == 0.2 else "")) for c in CUTOFFS]
    n, H = len(series), 1.3 + 2.55 * len(rows)
    w = 0.84 / n
    x = np.arange(len(ids))
    fig, axes = plt.subplots(len(rows), 1, figsize=(15 if n <= 2 else 19, H), sharex=True, facecolor=SURFACE, squeeze=False)
    axes = axes[:, 0]
    for ax, (m, scale, ylab, ymax, rtitle) in zip(axes, rows):
        top = np.zeros(len(ids))
        for k, (lab, col, hatch, T) in enumerate(series):
            P = T.pivot(index="donor", columns="program_id", values=m).reindex(columns=ids) * scale
            P.loc[:, P.notna().sum() < 3] = np.nan                         # a bar needs at least 3 donors
            pos = x + (k - (n - 1) / 2) * w + (0.03 if n == 4 and k >= 2 else -0.03 if n == 4 else 0)
            ax.bar(pos, P.mean(), width=w - 0.04, color=col, hatch=hatch, edgecolor=SURFACE, linewidth=0,
                   label=f"{lab} ({len(P)} donors)", zorder=2)
            ax.vlines(pos, P.quantile(0.25), P.quantile(0.75), color=INK, linewidth=0.6, zorder=3)
            top = np.fmax(top, P.mean().fillna(0).values)
        n_sig = 0
        for off, flag in stars.get(m, []):
            n_sig += int(flag.sum())
            for j in np.where(flag)[0]:
                ax.text(x[j] + off, min(top[j] + 9, 103) if ymax else top[j] * 1.06, "*", ha="center", va="center", fontsize=13, color=INK)
        if ymax:
            ax.set_ylim(0, ymax); ax.set_yticks([0, 25, 50, 75, 100])
        else:
            ax.set_ylim(0, None)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0); ax.set_axisbelow(True)
        for sp_ in ("top", "right", "left"):
            ax.spines[sp_].set_visible(False)
        ax.spines["bottom"].set_color("#b9b8b2"); ax.tick_params(colors=MUTED, length=0, labelsize=8)
        ax.set_ylabel(ylab, color=MUTED, fontsize=9)
        ax.set_title(rtitle + f"      * marked: {n_sig}", loc="left", fontsize=9.5, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.995, 1 - 0.08 / H), ncol=n, frameon=False, fontsize=9.5, labelcolor=INK)
    axes[-1].set_xticks(x); axes[-1].set_xticklabels(ids, rotation=90, fontsize=7.5, color=MUTED)
    axes[-1].set_xlim(-0.8, len(ids) - 0.2)
    fig.suptitle(title, x=0.008, y=1 - 0.12 / H, ha="left", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.008, 0.05 / H, foot, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.2 / H, 1, 1 - 0.5 / H)); pdf.savefig(fig, facecolor=SURFACE); plt.close(fig)


FOOT = ("Bar = mean over donors of the share of that donor's cells expressing the program. Line = middle half of donors. "
        "* = adjusted p < 0.05 and a difference of at least 10 cells per 100.")


def flags(R, grp, ids):
    """{measure: boolean per program} for one cell type: passes the test and the minimum difference."""
    out = {}
    for m in MEASURES[1:]:
        if m not in set(R.measure):
            continue
        r = R[(R.group == grp) & (R.measure == m)].set_index("program_id").reindex(ids)
        out[m] = ((r.p_adj < 0.05) & (r.delta.abs() >= MIN_DIFF[m])).values
    return out


def figure_bars(D, R, tissue, a_, b_, label, ids, pdf, paired):
    for grp in sorted(R.group.unique()):
        s = D[D.group == grp]
        if paired:
            both = set(s[s.disease == a_].donor) & set(s[s.disease == b_].donor); s = s[s.donor.isin(both)]
        f = flags(R, grp, ids)
        draw_bars(pdf, f"{tissue.capitalize()}, {grp} cells: {NAME[a_]} vs {NAME[b_]}, {label}",
                  [(NAME[d], COLOR[d], None, s[s.disease == d]) for d in (a_, b_)], {m: [(0, v)] for m, v in f.items()}, ids, FOOT)


def blood_three_states(L, T, ids):
    """Healthy, psoriasis and PsA in blood on one plot, as two pairs that each share lanes; and the size of each gap."""
    from matplotlib.backends.backend_pdf import PdfPages
    A, B = donor_table(L["blood"], lanes(2, 3, 4, 5)), donor_table(L["blood"], lanes(6, 7))
    T = T[T.tissue == "blood"]
    rows = []
    with PdfPages(os.path.join(OUT, "bars_blood_Healthy_PSO_PSA.pdf")) as pdf, PdfPages(os.path.join(OUT, "levels_blood_Healthy_PSO_PSA.pdf")) as lvl:
        for grp in sorted(set(A.group) & set(B.group)):
            S = [("Healthy, runs 02-05", COLOR["Healthy"], None, A[(A.group == grp) & (A.disease == "Healthy")]),
                 ("Psoriasis, runs 02-05", COLOR["PSO"], None, A[(A.group == grp) & (A.disease == "PSO")]),
                 ("Psoriasis, runs 06-07", COLOR["PSO"], "////", B[(B.group == grp) & (B.disease == "PSO")]),
                 ("PsA, runs 06-07", COLOR["PSA"], None, B[(B.group == grp) & (B.disease == "PSA")])]
            if min(t.donor.nunique() for *_, t in S) < 3:
                continue
            f1, f2 = flags(T[T.comparison == "Healthy vs PSO"], grp, ids), flags(T[T.comparison == "PSO vs PSA"], grp, ids)
            draw_bars(pdf, f"Blood, {grp} cells: healthy, psoriasis and PsA", S,
                      {m: [(-0.21, f1[m]), (0.21, f2[m])] for m in f1}, ids,
                      FOOT + " Compare inside each pair only: left pair = runs 02-05, right pair = runs 06-07. "
                             "The two psoriasis bars are the same disease in different runs.")
            f3, f4 = ({"level": [(-0.21, flags(T[T.comparison == c], grp, ids).get("level", np.zeros(len(ids), bool)))]} for c in ("Healthy vs PSO", "PSO vs PSA"))
            draw_bars(lvl, f"Blood, {grp} cells: how strongly the expressing cells express each program", S,
                      {"level": [(-0.21, f3["level"][0][1]), (0.21, f4["level"][0][1])]}, ids,
                      f"Bar = mean over donors of the mean score of that donor's cells above {LEVEL_CUTOFF:g}. A donor needs at least {MIN_EXPRESSING} such cells; "
                      "a bar needs 3 donors. Line = middle half of donors. * = adjusted p < 0.05 and a difference of at least 0.2. Compare inside each pair only.",
                      rows=[("level", 1, "Mean score of expressing cells", None, f"Cells with a score above {LEVEL_CUTOFF:g} only")])
            for m in MEASURES:
                mu = [t.pivot(index="donor", columns="program_id", values=m).reindex(columns=ids) for *_, t in S]
                mu = [q.mean().where(q.notna().sum() >= 3) for q in mu]
                for name, d in (("Healthy vs psoriasis (runs 02-05)", mu[1] - mu[0]), ("Psoriasis vs PsA (runs 06-07)", mu[3] - mu[2]),
                                ("Psoriasis runs 02-05 vs psoriasis runs 06-07 (runs only)", mu[2] - mu[1])):
                    d = d.abs()
                    rows.append(dict(cell_type=grp, measure=m, gap=name, median_abs_difference=round(float(d.median()), 4),
                                     programs_compared=int(d.notna().sum()),
                                     largest_abs_difference=round(float(d.max()), 4), program_of_largest=d.idxmax(),
                                     programs_with_difference_at_least_min=int((d >= MIN_DIFF[m]).sum()), min_difference=MIN_DIFF[m]))
    G = pd.DataFrame(rows); G.to_csv(os.path.join(OUT, "blood_three_states.csv"), index=False)
    return G


def figure_heatmap(C, tissue, ids):
    import matplotlib.pyplot as plt
    s = C[C.tissue == tissue]
    cols = list(s.groupby("group").n_cells.max().sort_values(ascending=False).index)
    nc = 3; nr = int(np.ceil(len(CUTOFFS) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.4 + 0.5 * len(cols) * nc, 11.5 * nr), facecolor=SURFACE)
    for ax, c in zip(np.ravel(axes), CUTOFFS):
        M = s.pivot(index="program_id", columns="group", values=f"share_{c:g}").reindex(index=ids, columns=cols) * 100
        im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8, color=MUTED)
        ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids, fontsize=7, color=MUTED)
        ax.tick_params(length=0)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(ids)), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=1.2); ax.tick_params(which="minor", length=0)
        ax.set_title(f"cell score above {c:g}" + ("  (in use)" if c == 0.2 else ""), fontsize=10, color=INK, loc="left")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02); cb.outline.set_visible(False)
    cb.set_label("Cells expressing, per 100 (all donors pooled)", color=MUTED, fontsize=9); cb.ax.tick_params(colors=MUTED, length=0, labelsize=8)
    fig.suptitle(f"{tissue.capitalize()}: share of each cell type's cells expressing each program, by cutoff", x=0.02, y=0.9, va="bottom",
                 ha="left", fontsize=12, color=INK, weight="bold")
    fig.savefig(os.path.join(OUT, f"heatmap_{tissue}.png"), dpi=110, facecolor=SURFACE, bbox_inches="tight"); plt.close(fig)


def cutoff_table(C, Cr):
    """Per tissue and cutoff: in how many cell types each program is expressed by at least half the cells,
    and how many cells 'express' a random gene set. Cell types with at least 200 cells."""
    rows = []
    for tissue in sorted(C.tissue.unique()):
        c, r = C[(C.tissue == tissue) & (C.n_cells >= 200)], Cr[(Cr.tissue == tissue) & (Cr.n_cells >= 200)]
        k = c.group.nunique()
        for cut in CUTOFFS:
            m = f"share_{cut:g}"
            n = c[c[m] >= 0.5].groupby("program_id").group.nunique().reindex(c.program_id.unique(), fill_value=0)
            rows.append(dict(tissue=tissue, cutoff=cut, cell_types=k, programs_in_no_cell_type=int((n == 0).sum()),
                             programs_in_one_cell_type=int((n == 1).sum()), programs_in_several=int(((n > 1) & (n < k)).sum()),
                             programs_in_every_cell_type=int((n == k).sum()),
                             random_set_cells_per_100_median=round(100 * float(r[m].median()), 1),
                             random_set_cells_per_100_95th=round(100 * float(r[m].quantile(0.95)), 1)))
    return pd.DataFrame(rows)


def contrast(W, ids, a_, b_, paired=False):
    """Same test as scripts/04_method_checks/disease_tests.py, but a donor with no value for a program is left out
    of that program's test (needed for `level`). At least 3 donors per state, or 4 pairs."""
    from scipy import stats
    rows = []
    for grp, sdf in W.groupby("group", observed=True):
        xa, xb = sdf[sdf.disease == a_].set_index("donor"), sdf[sdf.disease == b_].set_index("donor")
        if paired:
            both = xa.index.intersection(xb.index); xa, xb = xa.loc[both], xb.loc[both]
        A, B = xa[ids].to_numpy(float), xb[ids].to_numpy(float)
        for j, pid in enumerate(ids):
            x, y = A[:, j], B[:, j]
            if paired:
                ok = ~np.isnan(x) & ~np.isnan(y); x, y = x[ok], y[ok]
                if len(x) < 4:
                    continue
                pv = 1.0 if np.allclose(x, y) else stats.wilcoxon(x, y).pvalue
            else:
                x, y = x[~np.isnan(x)], y[~np.isnan(y)]
                if len(x) < 3 or len(y) < 3:
                    continue
                pv = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
            sd = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
            rows.append((pid, grp, len(x), len(y), x.mean(), y.mean(), y.mean() - x.mean(), sd, pv))
    R = pd.DataFrame(rows, columns=["program_id", "group", "n_a", "n_b", "mean_a", "mean_b", "delta", "pooled_sd", "p"])
    if len(R):
        R["p_adj"] = bh(R.p.values)
    return R


def smallest_p(na, nb, paired):
    from math import comb
    return 2 / 2 ** na if paired else 2 / comb(na + nb, na)


def compare(L, ids, sets, figures=False):
    """Donor tables, tests and one summary row per comparison x measure for the gene sets `ids`."""
    donors, tests, summ = [], [], []
    for tissue, label, keep, a_, b_, paired in PLAN:
        use = [i for i in ids[tissue]]
        D = donor_table(L[tissue], keep); D = D[D.disease.isin([a_, b_])]
        comp = f"{a_} vs {b_}"
        Rs = []
        for m in MEASURES:
            W = D.pivot(index=["donor", "group", "disease"], columns="program_id", values=m).reset_index()
            R = contrast(W, use, a_, b_, paired); R.insert(2, "measure", m); Rs.append(R)
            sig = R[R.p_adj < 0.05]; big = sig[sig.delta.abs() >= MIN_DIFF[m]]
            na, nb = int(R.n_a.max()), int(R.n_b.max())
            summ.append(dict(gene_sets=sets, tissue=tissue, comparison=comp, lanes=label, measure=m, donors_a=na, donors_b=nb,
                             cell_types=R.group.nunique(), tests=len(R), raw_p_below_0_05=int((R.p < 0.05).sum()),
                             significant=len(sig), significant_and_min_difference=len(big),
                             per_100_tests=round(100 * len(big) / max(len(R), 1), 1), min_difference=MIN_DIFF[m],
                             largest_abs_difference=round(float(R.delta.abs().max()), 3),
                             smallest_possible_p=smallest_p(na, nb, paired)))
        R = pd.concat(Rs, ignore_index=True); R.attrs["paired"] = paired
        if figures:
            from matplotlib.backends.backend_pdf import PdfPages
            with PdfPages(os.path.join(OUT, f"bars_{tissue}_{a_}_vs_{b_}.pdf")) as pdf:
                figure_bars(D, R, tissue, a_, b_, label, use, pdf, paired)
        for T, store in ((D, donors), (R, tests)):
            T = T.copy(); T.insert(0, "lanes", label); T.insert(0, "comparison", comp); T.insert(0, "tissue", tissue); store.append(T)
    return pd.concat(donors, ignore_index=True), pd.concat(tests, ignore_index=True), pd.DataFrame(summ)


def shares(L):
    """Every cell of each tissue, donors and disease states pooled: share expressing, per cell type and gene set."""
    cell = []
    for tissue in L:
        x = L[tissue].assign(group=L[tissue].subtype.map(LINEAGE).fillna("Other"))
        g = x[x.group != "Other"].groupby(["group", "program_id"], observed=True)[["n", "sum", "s_expr"] + [f"k_{c:g}" for c in CUTOFFS]].sum().reset_index()
        g["mean_score"] = g["sum"] / g.n
        g["level"] = (g.s_expr / g[f"k_{LEVEL_CUTOFF:g}"]).where(g[f"k_{LEVEL_CUTOFF:g}"] >= MIN_EXPRESSING)
        for c in CUTOFFS:
            g[f"share_{c:g}"] = g[f"k_{c:g}"] / g.n
        g.insert(0, "tissue", tissue); cell.append(g.rename(columns={"n": "n_cells"})[["tissue", "group", "program_id", "n_cells"] + MEASURES])
    C = pd.concat(cell, ignore_index=True); C["n_cells"] = C.n_cells.astype(int)
    return C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=130)
    ap.add_argument("--skip-bars", action="store_true", help="do not redraw the two-state barplot PDFs (they only change when the scoring changes)")
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    progs, meta = programs()
    L, Lr, rnd = {}, {}, {}
    for tissue in ("skin", "blood"):
        L[tissue] = score(tissue, progs, a.budget, t0)
        if L[tissue] is not None:
            rnd[tissue] = random_sets(tissue, progs)
            Lr[tissue] = score(tissue, rnd[tissue], a.budget, t0, tag="_random")
        if L[tissue] is None or Lr[tissue] is None:
            print(f"[budget] {tissue} scoring not finished; run again to continue"); return
        print(f"[score] {tissue}: {len(progs)} programs and {len(rnd[tissue])} random gene sets scored ({time.time()-t0:.0f}s)", flush=True)

    if time.time() - t0 > a.budget:
        print("[budget] scoring finished; run again for the tests and figures"); return
    import matplotlib; matplotlib.use("Agg")
    ids = {t: list(progs) for t in L}
    D, T, S = compare(L, ids, "57 programs", figures=not a.skip_bars)
    _, Tr, Sr = compare(Lr, {t: list(rnd[t]) for t in Lr}, f"{N_RANDOM * len(progs)} random gene sets")
    D.round(5).to_csv(os.path.join(OUT, "donor_proportions.csv.gz"), index=False, compression="gzip")
    T = T.merge(meta[["program_no", "label_rule"]].rename(columns={"program_no": "program_id", "label_rule": "label"}), on="program_id")
    T.round(6).to_csv(os.path.join(OUT, "proportion_tests.csv"), index=False)
    S = pd.concat([S, Sr], ignore_index=True).sort_values(["tissue", "comparison", "measure", "gene_sets"])
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    C = shares(L); C.round(5).to_csv(os.path.join(OUT, "celltype_shares.csv"), index=False)
    Cr = shares(Lr)
    q = Cr[Cr.n_cells >= 200].groupby(["tissue", "group"])[[f"share_{c:g}" for c in CUTOFFS]].describe(percentiles=[.5, .95])
    q = q.loc[:, (slice(None), ["50%", "95%", "max"])]; q.columns = [f"{m}_{k.replace('%', 'th')}" for m, k in q.columns]
    q.round(4).reset_index().to_csv(os.path.join(OUT, "random_shares.csv"), index=False)
    for tissue in L:
        figure_heatmap(C, tissue, list(progs))
    K = cutoff_table(C, Cr); K.to_csv(os.path.join(OUT, "cutoffs.csv"), index=False)
    G = blood_three_states(L, T, list(progs))
    print(); print(K.to_string(index=False))
    print(); print(G[G.measure.isin(["mean_score", "share_0.2"])].drop(columns=["min_difference"]).to_string(index=False))
    show = ["gene_sets", "tissue", "comparison", "measure", "donors_a", "donors_b", "tests", "significant", "significant_and_min_difference", "per_100_tests", "largest_abs_difference"]
    print(); print(S[show].to_string(index=False)); print(f"\ndone ({time.time()-t0:.0f}s): {OUT}")


if __name__ == "__main__":
    main()
