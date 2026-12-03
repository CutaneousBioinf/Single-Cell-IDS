"""
reported_genes.py — do we see the genes the source study of the blood data reported as differentially expressed?

The blood data (GSE194315) come from Liu et al. 2022, Front. Immunol. 13:835760 (PMID 35309349). Its
Figure 2C shows the top 30 differentially expressed genes per cell type for PsA vs healthy and PsA vs
psoriasis. The 30 genes, their direction in PsA (blue = up, red = down) and the cell types they are
marked in were read from that figure by eye and grouped into our four broad blood cell types, so the
gene list is exact but the cell-type assignment is approximate.
That study tested CELLS (negative binomial, run as a covariate, |log fold change| > 0.25).

Three ways of looking at the same genes, all as log2 fold change of mean normalised expression:
  1. THEIR WAY   all 28 lanes, every cell pooled by disease state            -> do we find the same genes?
  2. OUR WAY     one value per donor, only disease states that share lanes   -> does it hold in a fair design?
  3. RUNS ONLY   the same disease state in different runs                    -> how big a gap do runs alone make?
Also PsA vs healthy inside run 01, the only run with both (in different lanes).

  python scripts/04_method_checks/reported_genes.py        # checkpointed per lane; re-run until "done"
Writes results/04_method_checks/reported_genes.csv (one row per gene x cell type).
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from sc_ids import paths, units                                               # noqa: E402
from sc_ids.lineage import LINEAGE                                           # noqa: E402

OUT = os.path.join(paths.RESULTS, "04_method_checks")
T_, NK, MY, B = "T", "NK", "Myeloid", "B"
REPORTED = {  # gene: (direction in PsA, broad cell types it is marked in), from Figure 2C
    "ZFP36": ("down", [T_, NK]), "TXNIP": ("down", [B, T_]), "TSC22D3": ("down", [B, T_]), "TNFSF10": ("up", [MY]),
    "TNFAIP3": ("down", [MY, T_, NK]), "S100A11": ("up", [T_, MY]), "RPS26": ("down", [B, MY, T_, NK]), "RP11-160E2.6": ("up", [MY]),
    "NFKBIA": ("down", [MY, T_, NK]), "MT-ND3": ("up", [B, MY, T_, NK]), "MT-ND1": ("up", [B, MY, T_, NK]), "MT-CO3": ("up", [B, MY, T_, NK]),
    "MALAT1": ("up", [MY]), "LY6E": ("down", [MY]), "JUND": ("down", [T_, NK]), "JUNB": ("down", [MY, T_]), "JUN": ("down", [MY, T_, NK]),
    "HLA-DRB5": ("up", [B, MY]), "HLA-DQA2": ("up", [B, MY]), "GNLY": ("down", [T_]), "G0S2": ("down", [MY]),
    "FOS": ("down", [B, MY, T_, NK]), "EGR1": ("up", [MY]), "DYNLL1": ("up", [MY, T_]), "DUSP1": ("down", [MY, T_, NK]),
    "CXCR4": ("down", [T_, NK]), "CX3CR1": ("up", [MY, T_, NK]), "CD69": ("down", [T_, NK]), "BTG2": ("up", [MY]), "ACTB": ("down", [MY]),
}
MIN_CELLS, LFC = 20, 0.25
run_of = lambda u: u[5:7]


def present():
    have = set(units.genes("blood"))
    return [g for g in REPORTED if g in have]


def collect(budget, t0):
    """Per lane x donor x cell type x disease: cells and summed counts-per-10,000 of each gene."""
    genes = present()
    col = pd.Index(units.genes("blood")).get_indexer(genes)
    tmp = os.path.join(units.WORK, "scores", "reported_genes_fig2c"); os.makedirs(tmp, exist_ok=True)
    parts = []
    for u in units.stage_units("blood", "all"):
        f = os.path.join(tmp, f"{u}.pkl")
        if not os.path.exists(f):
            if time.time() - t0 > budget:
                return None
            a = units.read_unit("blood", u)
            X = sp.csr_matrix(a.X, dtype=np.float64)
            tot = np.asarray(X.sum(axis=1)).ravel(); tot[tot == 0] = 1
            G = (sp.diags(1e4 / tot) @ X)[:, col].toarray()
            o = a.obs
            d = pd.DataFrame(G, columns=genes)
            d["donor"], d["disease"] = o["donor"].astype(str).values, o["disease_fine"].astype(str).values
            d["group"] = o["subtype"].astype(str).map(LINEAGE).fillna("Other").values
            g = d.groupby(["donor", "group", "disease"], observed=True)
            s = g[genes].sum(); s.insert(0, "n", g.size()); s = s.reset_index(); s.insert(0, "unit", u)
            s.to_pickle(f + ".tmp"); os.replace(f + ".tmp", f)
        parts.append(pd.read_pickle(f))
    return pd.concat(parts, ignore_index=True)


def pooled(S, genes, keep=None):
    """Their way: log2(mean + 1) over all cells of a disease state and cell type."""
    S = S if keep is None else S[S.unit.map(run_of).isin(keep)]
    a = S.groupby(["group", "disease"], observed=True)[["n"] + genes].sum()
    return np.log2(a[genes].div(a.n, axis=0) + 1)


def donors(S, genes, runs):
    """Our way: one log2(mean + 1) per donor, from lanes of the given runs (>= MIN_CELLS cells per lane first)."""
    S = S[S.unit.map(run_of).isin(runs) & (S.n >= MIN_CELLS)]
    a = S.groupby(["donor", "group", "disease"], observed=True)[["n"] + genes].sum()
    return np.log2(a[genes].div(a.n, axis=0) + 1).reset_index()


def gap(A, B, gene):
    """log2 fold change B over A between two sets of donors, Mann-Whitney p, donors."""
    if len(A) < 3 or len(B) < 3:
        return np.nan, np.nan, f"{len(A)} vs {len(B)}"
    return float(B[gene].mean() - A[gene].mean()), float(stats.mannwhitneyu(A[gene], B[gene], alternative="two-sided").pvalue), f"{len(A)} vs {len(B)}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=130); a = ap.parse_args()
    t0 = time.time()
    S = collect(a.budget, t0)
    if S is None:
        print("[budget] not finished; run again to continue"); return
    genes = present()
    absent = [g for g in REPORTED if g not in genes]
    if absent:
        print(f"not in the data, left out: {', '.join(absent)}")
    P = pooled(S, genes)
    d0205, d0607, d01 = donors(S, genes, ["02", "03", "04", "05"]), donors(S, genes, ["06", "07"]), donors(S, genes, ["01"])
    sel = lambda D, grp, dis: D[(D.group == grp) & (D.disease == dis)]
    rows = []
    for gene, (direction, where) in REPORTED.items():
        if gene not in genes:
            continue
        sign = 1 if direction == "up" else -1
        for grp in where:
            r = dict(gene=gene, cell_type=grp, reported_in_PsA=direction)
            # 1. their way: every cell of all 28 lanes
            r["pooled_PsA_vs_healthy"] = float(P.loc[(grp, "PSA"), gene] - P.loc[(grp, "Healthy"), gene])
            r["pooled_PsA_vs_psoriasis"] = float(P.loc[(grp, "PSA"), gene] - P.loc[(grp, "PSO"), gene])
            r["pooled_same_direction"] = bool(sign * r["pooled_PsA_vs_healthy"] > 0 or sign * r["pooled_PsA_vs_psoriasis"] > 0)
            r["pooled_same_direction_both"] = bool(sign * r["pooled_PsA_vs_healthy"] > 0 and sign * r["pooled_PsA_vs_psoriasis"] > 0)
            r["pooled_reaches_0.25"] = bool(sign * r["pooled_PsA_vs_healthy"] >= LFC or sign * r["pooled_PsA_vs_psoriasis"] >= LFC)
            # 2. our way: donors, shared lanes
            for name, D, x, y in (("donor_PsA_vs_psoriasis_runs06-07", d0607, "PSO", "PSA"), ("donor_psoriasis_vs_healthy_runs02-05", d0205, "Healthy", "PSO"),
                                  ("donor_PsA_vs_healthy_run01_different_lanes", d01, "Healthy", "PSA")):
                r[name], r[name + "_p"], r[name + "_donors"] = gap(sel(D, grp, x), sel(D, grp, y), gene)
            # 3. runs only: same disease, different runs
            for name, A, B in (("runs_PsA_run01_vs_runs06-07", sel(d01, grp, "PSA"), sel(d0607, grp, "PSA")),
                               ("runs_healthy_run01_vs_runs02-05", sel(d01, grp, "Healthy"), sel(d0205, grp, "Healthy")),
                               ("runs_psoriasis_runs02-05_vs_runs06-07", sel(d0205, grp, "PSO"), sel(d0607, grp, "PSO"))):
                r[name], r[name + "_p"], r[name + "_donors"] = gap(A, B, gene)
            rows.append(r)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, "reported_genes.csv"), index=False)
    show = ["gene", "cell_type", "reported_in_PsA", "pooled_PsA_vs_healthy", "pooled_PsA_vs_psoriasis", "donor_PsA_vs_psoriasis_runs06-07",
            "donor_PsA_vs_psoriasis_runs06-07_p", "donor_psoriasis_vs_healthy_runs02-05", "donor_PsA_vs_healthy_run01_different_lanes",
            "runs_PsA_run01_vs_runs06-07", "runs_healthy_run01_vs_runs02-05", "runs_psoriasis_runs02-05_vs_runs06-07"]
    pd.set_option("display.width", 320)
    print(R[show[:9]].rename(columns=lambda c: c.replace("donor_", "d:").replace("pooled_", "p:").replace("runs_", "r:")).round(2).to_string(index=False))
    n = len(R)
    s0 = np.where(R.reported_in_PsA == "up", 1, -1)
    print(f"\n{n} reported gene x cell type pairs")
    print(f"  their way, same direction in PsA vs healthy or PsA vs psoriasis: {int(R.pooled_same_direction.sum())} (in both: {int(R.pooled_same_direction_both.sum())}); "
          f"and at least {LFC}: {int(R['pooled_reaches_0.25'].sum())}")
    r1 = R["donor_PsA_vs_healthy_run01_different_lanes"]
    print(f"  PsA vs healthy inside run 01 (different lanes): same direction {int((s0 * r1 > 0).sum())}; at least {LFC}: {int((s0 * r1 >= LFC).sum())}; opposite and at least {LFC}: {int((s0 * r1 <= -LFC).sum())}")
    h = R["runs_healthy_run01_vs_runs02-05"].abs()
    print(f"  healthy donors, run 01 vs runs 02-05: pairs differing by at least {LFC}: {int((h >= LFC).sum())}; largest {h.max():.2f} ({R.gene[h.idxmax()]}, {R.cell_type[h.idxmax()]})")
    print(f"  genes: {R.gene.nunique()}")
    s = np.where(R.reported_in_PsA == "up", 1, -1)
    d = R["donor_PsA_vs_psoriasis_runs06-07"]
    print(f"  our way, PsA vs psoriasis in shared lanes: same direction {int((s * d > 0).sum())}; at least {LFC}: {int((s * d >= LFC).sum())}; p < 0.05: {int((R['donor_PsA_vs_psoriasis_runs06-07_p'] < 0.05).sum())}")
    print(f"done ({time.time()-t0:.0f}s): {os.path.join(OUT, 'reported_genes.csv')}")


if __name__ == "__main__":
    main()
