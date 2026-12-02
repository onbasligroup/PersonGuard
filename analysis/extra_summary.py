import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

CELL = ["scenario", "L", "n", "eps"]
NEW = ["private_select_cert1", "private_select_cert1_gated", "dct_uncentred_tuned"]
CHECK = ["rmse_db", "rmse_db_vs_muR", "sigma", "k", "C", "accept_rate", "coverage", "U_rmse_db", "candidate_rmse_db_vs_muR"]
KEEP = CELL + ["cohort", "draw", "method", "R", "chosen", "gate_on", "cert1_margin_db", "cert1_statistic", "cert1_scale_db",
               "cert1_level"] + CHECK


def load(folder):
    files = sorted(glob.glob(str(Path(folder) / "utility_*.csv.gz")))
    parts = []
    for f in files:
        head = pd.read_csv(f, nrows=0).columns
        parts.append(pd.read_csv(f, usecols=[c for c in KEEP if c in head], low_memory=False))
    if not parts:
        raise SystemExit(f"no utility files in {folder}")
    df = pd.concat(parts, ignore_index=True)
    if not set(NEW) <= set(df.method.unique()):
        raise SystemExit(f"{folder} does not contain the new methods")
    return df, len(files)


def reproduction(old_dir, new_dir):
    key = CELL + ["cohort", "draw", "method"]
    out = {"files_compared": 0, "files_missing_in_old": [], "old_rows": 0, "matching_new_rows": 0, "same_keys": True,
           "chosen_equal": True, "nan_pattern_equal": True, "max_abs_diff": 0.0, "max_abs_diff_by_column": {c: 0.0 for c in CHECK}}
    for f in sorted(glob.glob(str(Path(new_dir) / "utility_*.csv.gz"))):
        g = Path(old_dir) / Path(f).name
        if not g.exists():
            out["files_missing_in_old"].append(Path(f).name)
            continue
        cols = key + CHECK + ["chosen"]
        a = pd.read_csv(g, usecols=cols, low_memory=False, float_precision="round_trip").sort_values(key).reset_index(drop=True)
        b = pd.read_csv(f, usecols=cols, low_memory=False, float_precision="round_trip")
        b = b[b.method.isin(a.method.unique())].sort_values(key).reset_index(drop=True)
        out["files_compared"] += 1
        out["old_rows"] += int(len(a))
        out["matching_new_rows"] += int(len(b))
        if len(a) != len(b) or not a[key].equals(b[key]):
            out["same_keys"] = False
            continue
        out["chosen_equal"] &= bool(a.chosen.fillna("").equals(b.chosen.fillna("")))
        for c in CHECK:
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            both = np.isfinite(x) & np.isfinite(y)
            out["nan_pattern_equal"] &= bool(np.array_equal(np.isfinite(x), np.isfinite(y)))
            if both.any():
                out["max_abs_diff_by_column"][c] = max(out["max_abs_diff_by_column"][c], float(np.max(np.abs(x[both] - y[both]))))
    out["max_abs_diff"] = max(out["max_abs_diff_by_column"].values())
    same = bool(out["files_compared"] > 0 and not out["files_missing_in_old"] and out["same_keys"] and out["chosen_equal"]
                and out["nan_pattern_equal"])
    out["identical"] = bool(same and out["max_abs_diff"] == 0)
    out["equal_to_1e-9"] = bool(same and out["max_abs_diff"] <= 1e-9)
    return out


def cells_vs(med, m, ref):
    a, b = med[m], med[ref]
    return {"worse": int((a > b + 1e-12).sum()), "better": int((a < b - 1e-12).sum()), "worst_ratio": float((a / b).max())}


def certificate(U, med, beta):
    pub = U[U.method == "public_only"].groupby(CELL + ["cohort"])[["rmse_db", "rmse_db_vs_muR"]].first()
    pub.columns = ["pub_mu", "pub_muR"]
    out = {"false_accept_level": beta}
    for name, m in (("two_bound", "private_select_cert"), ("one_query", "private_select_cert1"),
                    ("two_bound_gated", "private_select_cert_gated"), ("one_query_gated", "private_select_cert1_gated")):
        d = U[U.method == m].merge(pub, left_on=CELL + ["cohort"], right_index=True, how="left")
        cert = d[d.chosen != "public_gate"]
        acc = cert[cert.accept_rate == 1]
        better = cert.candidate_rmse_db_vs_muR < cert.pub_muR
        fa = (cert.accept_rate == 1) & ~better
        strict = (cert.accept_rate == 1) & (cert.candidate_rmse_db_vs_muR > cert.pub_muR)
        per_cell = fa.groupby([cert[c] for c in CELL]).sum()
        ne = cert.n * cert.eps
        o = {"runs": int(len(d)), "gate_fallbacks": int(len(d) - len(cert)), "certified_runs": int(len(cert)),
             "published": int(len(acc)), "published_pct_of_certified": float(100 * len(acc) / max(1, len(cert))),
             "candidate_better_pct": float(100 * better.mean()),
             "published_pct_when_better": float(100 * cert.accept_rate[better].mean()),
             "false_accepts": int(fa.sum()), "false_accepts_pct_of_all_runs": float(100 * fa.sum() / len(d)),
             "strictly_worse_published": int(strict.sum()),
             "strictly_worse_pct_of_all_runs": float(100 * strict.sum() / len(d)),
             "max_false_accepts_in_cell": int(per_cell.max()), "runs_per_cell": int(cert.groupby(CELL).size().max()),
             "tail_probability_of_that_count_at_level": float(binom.sf(per_cell.max() - 1, int(cert.groupby(CELL).size().max()), beta)),
             "published_not_better_than_reference_vs_mu": int((acc.rmse_db >= acc.pub_mu).sum()),
             "published_pct_by_n_eps": {f"{k:g}": float(100 * v) for k, v in cert.accept_rate.groupby(ne).mean().items()},
             "published_by_scenario": {k: [int(v.sum()), int((v.index.size))] for k, v in cert.accept_rate.groupby(cert.scenario)},
             "not_better_vs_mu_by_scenario": {k: [int(len(v)), int((v.rmse_db >= v.pub_mu).sum())] for k, v in acc.groupby("scenario")},
             "cells_vs_reference": cells_vs(med, m, "public_only"), "cells_vs_fixed_dct": cells_vs(med, m, "dct_centred")}
        out[name] = o
    a = U[U.method == "private_select_cert"].sort_values(CELL + ["cohort", "draw"]).reset_index(drop=True)
    b = U[U.method == "private_select_cert1"].sort_values(CELL + ["cohort", "draw"]).reset_index(drop=True)
    out["same_candidates"] = bool(len(a) == len(b) and np.array_equal(a.candidate_rmse_db_vs_muR.to_numpy(), b.candidate_rmse_db_vs_muR.to_numpy())
                                  and a.chosen.equals(b.chosen))
    out["both_publish"] = int(((a.accept_rate == 1) & (b.accept_rate == 1)).sum())
    out["only_two_bound_publishes"] = int(((a.accept_rate == 1) & (b.accept_rate != 1)).sum())
    out["only_one_query_publishes"] = int(((a.accept_rate != 1) & (b.accept_rate == 1)).sum())
    out["cells_one_query_vs_two_bound"] = cells_vs(med, "private_select_cert1", "private_select_cert")
    out["cells_one_query_vs_two_bound_gated"] = cells_vs(med, "private_select_cert1_gated", "private_select_cert_gated")
    return out


def headline(med, methods, n, eps, L):
    out = {}
    for s in sorted(set(med.index.get_level_values("scenario"))):
        if (s, L, n, eps) in med.index:
            out[s] = {m: float(med.loc[(s, L, n, eps), m]) for m in methods if m in med.columns}
    return out


def ablation(U, med):
    sc = pd.Series(med.index.get_level_values("scenario"), index=med.index)
    a, c, w = med["dct_uncentred_tuned"], med["dct_centred"], med["workshop_dct7_uncentred"]
    k = U[U.method == "dct_uncentred_tuned"].groupby(CELL)["k"].first()
    kc = U[U.method == "dct_centred"].groupby(CELL)["k"].first()
    sg = U[U.method.isin(["dct_uncentred_tuned", "dct_centred", "workshop_dct7_uncentred"])].groupby(CELL + ["method"])["sigma"].first().unstack("method")
    return {"centred_better_cells": int((c < a - 1e-12).sum()), "cells": int(len(med)),
            "centred_better_by_scenario": {k_: [int(v.sum()), int(len(v))] for k_, v in (c < a - 1e-12).groupby(sc)},
            "median_ratio_uncentred_tuned_over_centred_by_scenario": (a / c).groupby(sc).median().to_dict(),
            "tuned_better_than_dct7_cells": int((a < w - 1e-12).sum()),
            "rank_uncentred_tuned_counts": {str(int(x)): int(v) for x, v in k.value_counts().sort_index().items()},
            "rank_centred_counts": {str(int(x)): int(v) for x, v in kc.value_counts().sort_index().items()},
            "sigma_ratio_uncentred_tuned_over_centred_median": float((sg["dct_uncentred_tuned"] / sg["dct_centred"]).median())}


def rank_and_sigma(U, n, eps, L):
    hk = U[(U.n == n) & (U.eps == eps) & (U.L == L) & U.method.isin(["dct_uncentred_tuned", "dct_centred"])]
    return {f"{s}|{m}": [int(g.k.iloc[0]), float(g.sigma.iloc[0]), float(g.C.iloc[0])] for (s, m), g in hk.groupby(["scenario", "method"])}


def site_counts(features):
    meta = Path(features) / "cinc2021" / "meta.csv"
    if not meta.exists():
        return {"missing": str(meta)}
    return {str(k): int(v) for k, v in pd.read_csv(meta, usecols=["site"], low_memory=False).site.value_counts().items()}


def part(S, name, fn):
    try:
        S[name] = fn()
    except Exception as e:
        S[name] = {"error": f"{type(e).__name__}: {e}"}
    return "error" not in S[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", default=None)
    ap.add_argument("--features", default=None)
    ap.add_argument("--out", default="extra_summary.json")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--cap", type=int, default=1)
    a = ap.parse_args()
    U, nfiles = load(a.new)
    med = U.groupby(CELL + ["method"])["rmse_db"].median().unstack("method")
    beta = float(U.cert1_level.dropna().iloc[0])
    S = {"files": nfiles, "rows": int(len(U)), "methods": int(U.method.nunique()), "cells": int(len(med)),
         "rows_per_method": int(U.groupby("method").size().max())}
    print(f"files {nfiles}, rows {S['rows']}, methods {S['methods']}, cells {S['cells']}")
    if a.old and part(S, "reproduction_of_old_rows", lambda: reproduction(a.old, a.new)):
        r = S["reproduction_of_old_rows"]
        print(f"old rows reproduced: files {r['files_compared']}, rows {r['old_rows']}, same keys {r['same_keys']}, "
              f"identical {r['identical']}, equal to 1e-9 {r['equal_to_1e-9']}, max abs diff {r['max_abs_diff']}")
    if part(S, "certificate", lambda: certificate(U, med, beta)):
        c = S["certificate"]
        print(f"same candidates for both rules: {c['same_candidates']}")
        for k in ("two_bound", "one_query", "two_bound_gated", "one_query_gated"):
            o = c[k]
            print(f"{k:16s} published {o['published_pct_of_certified']:.2f}% of certified runs; when better {o['published_pct_when_better']:.2f}%; "
                  f"false accepts {o['false_accepts_pct_of_all_runs']:.3f}% of runs, max {o['max_false_accepts_in_cell']} in a cell; "
                  f"cells worse than reference {o['cells_vs_reference']['worse']}, worst ratio {o['cells_vs_reference']['worst_ratio']:.2f}; "
                  f"cells worse than fixed DCT {o['cells_vs_fixed_dct']['worse']}")
    if part(S, "ablation", lambda: ablation(U, med)):
        ab = S["ablation"]
        print(f"centred DCT better than uncentred tuned DCT in {ab['centred_better_cells']} of {ab['cells']} cells")
    methods = ["public_only", "workshop_dct7_uncentred", "dct_uncentred_tuned", "dct_centred", "private_select_gated",
               "private_select_cert_gated", "private_select_cert1_gated", "private_select_cert", "private_select_cert1"]
    if part(S, "headline", lambda: headline(med, methods, a.n, a.eps, a.cap)):
        for s, v in S["headline"].items():
            print(f"{s:36s} " + " ".join(f"{m.replace('private_select', 'sel')}={x:.3f}" for m, x in v.items()))
    part(S, "headline_rank_and_sigma", lambda: rank_and_sigma(U, a.n, a.eps, a.cap))
    if a.features and part(S, "cinc2021_site_counts", lambda: site_counts(a.features)):
        print("cinc2021 sites:", S["cinc2021_site_counts"])
    Path(a.out).write_text(json.dumps(S, indent=1))
    failed = [k for k, v in S.items() if isinstance(v, dict) and "error" in v]
    if failed:
        print("parts with an error:", ", ".join(failed))
    print("written", a.out)


if __name__ == "__main__":
    main()
