"""
score_genes_by_disease.py — scanpy's score_genes on every program, compared between disease states in blood.

The program score used everywhere in this repo IS scanpy.tl.score_genes (ctrl_size 50, n_bins 25,
random_state 0), computed lane by lane (sc_ids.units; scripts/04_method_checks/validate_scoring.py
shows it equals sc.tl.score_genes on the merged object). --check repeats that comparison for the 57
programs on two lanes.

Each donor gets one value per program and cell type: the mean score of that donor's cells. Disease
states are then compared across donors (Mann-Whitney, Benjamini-Hochberg within a comparison).
Comparisons, from most to least trustworthy:
  shared lanes      healthy vs psoriasis (runs 02-05), psoriasis vs PsA (runs 06-07)
  same run only     healthy vs PsA in run 01, where the two groups sit in different lanes
  all lanes pooled  healthy vs PsA and healthy vs psoriasis over all 28 lanes: the groups are mostly in
                    different runs, so a difference can be the run
  runs only         the SAME disease state in different runs: how big a difference runs alone make
Random gene sets (5 per program, matched expression) go through the same tests.

  python scripts/05_cell_proportions/score_genes_by_disease.py [--check]
Writes results/05_cell_proportions/score_genes_blood.csv, score_genes_blood_tests.csv.gz, score_genes_blood.pdf
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import program_proportions as PP                                              # noqa: E402
from program_proportions import units, lanes, OUT, COLOR, SURFACE, INK, MUTED  # noqa: E402

MIN_DIFF = 0.2
ALL = None
# name, kind, (label a, disease a, lanes a), (label b, disease b, lanes b)
PLAN = [
    ("Healthy vs psoriasis, runs 02-05", "shared lanes", ("Healthy", "Healthy", lanes(2, 3, 4, 5)), ("Psoriasis", "PSO", lanes(2, 3, 4, 5))),
    ("Psoriasis vs PsA, runs 06-07", "shared lanes", ("Psoriasis", "PSO", lanes(6, 7)), ("PsA", "PSA", lanes(6, 7))),
    ("Healthy vs PsA, run 01", "same run, different lanes", ("Healthy", "Healthy", lanes(1)), ("PsA", "PSA", lanes(1))),
    ("Healthy vs PsA, all 28 lanes", "pooled, mostly different runs", ("Healthy", "Healthy", ALL), ("PsA", "PSA", ALL)),
    ("Healthy vs psoriasis, all 28 lanes", "pooled, partly different runs", ("Healthy", "Healthy", ALL), ("Psoriasis", "PSO", ALL)),
    ("Healthy: run 01 vs runs 02-05", "runs only", ("Healthy, run 01", "Healthy", lanes(1)), ("Healthy, runs 02-05", "Healthy", lanes(2, 3, 4, 5))),
    ("PsA: run 01 vs runs 06-07", "runs only", ("PsA, run 01", "PSA", lanes(1)), ("PsA, runs 06-07", "PSA", lanes(6, 7))),
    ("Psoriasis: runs 02-05 vs runs 06-07", "runs only", ("Psoriasis, runs 02-05", "PSO", lanes(2, 3, 4, 5)), ("Psoriasis, runs 06-07", "PSO", lanes(6, 7))),
]
FIG_ROWS = [0, 1, 2, 5]                                   # the comparisons drawn, one row each
HATCH = {"Healthy, run 01": "////", "PsA, run 01": "////", "Psoriasis, runs 06-07": "////"}


def side(L, disease, keep, label):
    D = PP.donor_table(L, keep)
    D = D[D.disease == disease][["donor", "group", "program_id", "n_cells", "mean_score"]]
    return D.assign(disease=label)


def run(L, ids, sets):
    summ, detail, tables = [], [], {}
    for name, kind, (la, da, ka), (lb, db, kb) in PLAN:
        A, B = side(L, da, ka, la), side(L, db, kb, lb)
        W = pd.concat([A, B]).pivot(index=["donor", "group", "disease"], columns="program_id", values="mean_score").reset_index()
        R = PP.contrast(W, ids, la, lb)
        sig = R[R.p_adj < 0.05]; big = sig[sig.delta.abs() >= MIN_DIFF]
        summ.append(dict(gene_sets=sets, comparison=name, design=kind, donors_a=int(R.n_a.max()), donors_b=int(R.n_b.max()), tests=len(R),
                         adjusted_p_below_0_05=len(sig), and_difference_at_least_0_2=len(big), per_100_tests=round(100 * len(big) / len(R), 1),
                         differences_at_least_0_2_any_p=int((R.delta.abs() >= MIN_DIFF).sum()), largest_abs_difference=round(float(R.delta.abs().max()), 3)))
        R.insert(0, "design", kind); R.insert(0, "comparison", name); detail.append(R); tables[name] = (A, B, R)
    return pd.DataFrame(summ), pd.concat(detail, ignore_index=True), tables


def figure(tables, ids):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    base = {"Healthy": COLOR["Healthy"], "Psoriasis": COLOR["PSO"], "PsA": COLOR["PSA"]}
    x = np.arange(len(ids)); w = 0.4; H = 1.3 + 2.6 * len(FIG_ROWS)
    with PdfPages(os.path.join(OUT, "score_genes_blood.pdf")) as pdf:
        for grp in ("T", "NK", "Myeloid", "B"):
            fig, axes = plt.subplots(len(FIG_ROWS), 1, figsize=(15, H), sharex=True, facecolor=SURFACE)
            for ax, k in zip(axes, FIG_ROWS):
                name, kind = PLAN[k][0], PLAN[k][1]
                A, B, R = tables[name]
                r = R[R.group == grp].set_index("program_id").reindex(ids)
                for j, T in enumerate((A, B)):
                    T = T[T.group == grp]; lab = T.disease.iloc[0] if len(T) else ""
                    P = T.pivot(index="donor", columns="program_id", values="mean_score").reindex(columns=ids)
                    pos = x + (j - 0.5) * w
                    ax.bar(pos, P.mean(), width=w - 0.05, color=base[lab.split(",")[0]], hatch=HATCH.get(lab), edgecolor=SURFACE, linewidth=0,
                           label=f"{lab} ({len(P)} donors)", zorder=2)
                    ax.vlines(pos, P.quantile(0.25), P.quantile(0.75), color=INK, linewidth=0.6, zorder=3)
                flag = ((r.p_adj < 0.05) & (r.delta.abs() >= MIN_DIFF)).values
                top = np.fmax(r.mean_a, r.mean_b).values
                for j in np.where(flag)[0]:
                    ax.text(x[j], max(top[j], 0) + 0.12, "*", ha="center", va="center", fontsize=13, color=INK)
                ax.axhline(0, color="#b9b8b2", linewidth=0.8, zorder=1); ax.set_facecolor(SURFACE)
                ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0); ax.set_axisbelow(True)
                for s_ in ("top", "right", "left", "bottom"):
                    ax.spines[s_].set_visible(False)
                ax.tick_params(colors=MUTED, length=0, labelsize=8); ax.set_ylabel("Mean score_genes score", color=MUTED, fontsize=9)
                ax.set_title(f"{name}   ({kind})      * marked: {int(flag.sum())} of {int(r.p.notna().sum())}", loc="left", fontsize=9.5, color=INK)
                ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
            axes[-1].set_xticks(x); axes[-1].set_xticklabels(ids, rotation=90, fontsize=7.5, color=MUTED); axes[-1].set_xlim(-0.8, len(ids) - 0.2)
            fig.suptitle(f"Blood, {grp} cells: scanpy score_genes score of each program, by disease state", x=0.008, y=1 - 0.12 / H, ha="left",
                         fontsize=12.5, color=INK, weight="bold")
            fig.text(0.008, 0.05 / H, "Bar = mean over donors of that donor's mean score. Line = middle half of donors. * = adjusted p < 0.05 and a difference of at least 0.2. "
                     "Hatched = the same disease state in other runs.", fontsize=8, color=MUTED)
            fig.tight_layout(rect=(0, 0.2 / H, 1, 1 - 0.4 / H)); pdf.savefig(fig, facecolor=SURFACE); plt.close(fig)


def check(progs, us=("PBMC-03-1", "PBMC-06-1")):
    """scanpy.tl.score_genes itself on the merged lanes, against the lane-by-lane route used everywhere else."""
    import scanpy as sc, anndata as ad
    m = ad.concat([units.read_unit("blood", u) for u in us], join="inner")
    sc.pp.normalize_total(m, target_sum=1e4); sc.pp.log1p(m)
    ref = {}
    for pid, g in progs.items():
        g = [x for x in g if x in m.var_names]
        if len(g) >= 2:
            sc.tl.score_genes(m, g, ctrl_size=50, n_bins=25, score_name="s", random_state=0); ref[pid] = m.obs["s"].values.copy()
    mine = {u: s for u, o, s, ids_ in units.iter_scores("blood", progs, list(us))}
    S = np.vstack([mine[u] for u in us]); ids_ = [p for p in progs if p in ref]
    d = max(float(np.abs(S[:, j] - ref[p]).max()) for j, p in enumerate(ids_))
    print(f"[check] sc.tl.score_genes on {m.n_obs:,} merged cells of {', '.join(us)} vs the lane-by-lane score, {len(ids_)} programs: "
          f"largest difference in any cell {d:.1e}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--budget", type=float, default=130); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(); t0 = time.time()
    progs, meta = PP.programs(); ids = list(progs)
    if a.check:
        check(progs)
    L = PP.score("blood", progs, a.budget, t0)
    rnd = PP.random_sets("blood", progs) if L is not None else None
    Lr = PP.score("blood", rnd, a.budget, t0, tag="_random") if L is not None else None
    if L is None or Lr is None:
        print("[budget] scoring not finished; run again to continue"); return
    S, T, tables = run(L, ids, "57 programs")
    Sr, _, _ = run(Lr, list(rnd), f"{len(rnd)} random gene sets")
    S = pd.concat([S, Sr], ignore_index=True)
    S.to_csv(os.path.join(OUT, "score_genes_blood.csv"), index=False)
    T = T.merge(meta[["program_no", "label_rule"]].rename(columns={"program_no": "program_id", "label_rule": "label"}), on="program_id")
    T.round(5).to_csv(os.path.join(OUT, "score_genes_blood_tests.csv.gz"), index=False, compression="gzip")
    figure(tables, ids)
    pd.set_option("display.width", 250)
    print(S.to_string(index=False)); print(f"\ndone ({time.time()-t0:.0f}s): {OUT}")


if __name__ == "__main__":
    main()
