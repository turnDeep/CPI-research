"""フェーズ2 第18弾 (PHASE2.md の事前固定どおり)。
打開フロンティア項目1「全モデル・アンサンブル」の未実施部分:
  EXP2-0057 W18_ens_all_mean   : 全候補モデルの単純平均
  EXP2-0058 W18_ens_all_median : 全候補モデルの中央値
  EXP2-0059 W18_ens_all_trim   : 全候補モデルのトリム平均 (各裾10%)
構成員は各 wave の results_p2_wave*.json で candidate==true かつ OOS n=78
かつ pred ファイルありのセット。除外は PHASE2.md 第18弾事前固定のとおり。
評価は OOS 共通78か月のみ。DEV 予測は保存済み pred ファイルにないため
DEV は評価できず、3腕とも candidate は false (ランキング対象外)。
混合比の探索なし。
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, TARGETS

BASE = os.path.dirname(os.path.abspath(__file__))

EXCLUDE_SETS = {
    "S4_mh0_emp0",            # OOS n=77 (2025-09 欠落)、origin 集合が異なる
    "W9_ppi0", "W9_ppi0_claims_v",  # ゲートON 15か月のみ
    "W9_ppi1_diag", "W8_exp_cur_diag", "W8_claims_cur_diag",
    "W3_fact_frrev", "W3_fact_revfr", "W3_fact_revrev",  # 診断専用・先読みあり
    "W10_onset_class", "W7_onset_diag",  # 診断
}
EXPECTED_N = {"headline": 48, "core": 49}
# OOS は 2020-01〜2026-10 のうち 78起源 (2025-10・2025-11・2025-12・
# 2026-01 の 4か月は欠落)。参照 (S3_mh0) の origin 集合を正とする。


def load_results():
    merged = {}
    for path in sorted(glob.glob(os.path.join(BASE, "results_p2_wave*.json"))):
        if "_v1" in path or "_prefix" in path or "_preunified" in path:
            continue
        d = json.load(open(path))
        merged.update(d.get("results", {}))
    return merged


def paired(a_df, b_df, key):
    a = a_df.set_index("origin"); b = b_df.set_index("origin")
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def onset_sse_share(df):
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    tot = float(np.sum((d["pred"] - d["y"]) ** 2))
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3]
    on = float(np.sum((onset["pred"] - onset["y"]) ** 2)) if len(onset) else 0.0
    return on / tot if tot > 0 else None


def combine(members, kind):
    """members: list of DataFrames (origin-indexed, columns y/pred/y_prev).
    kind: mean / median / trim (各裾10% = floor(0.10*n) 員を除外)."""
    P = pd.concat([m["pred"] for m in members], axis=1)
    assert P.shape[0] == 78 and P.notna().all().all(), "member frame incomplete"
    if kind == "mean":
        pred = P.mean(axis=1)
    elif kind == "median":
        pred = P.median(axis=1)
    elif kind == "trim":
        n = P.shape[1]
        k = int(np.floor(0.10 * n))
        arr = np.sort(P.values, axis=1)
        pred = pd.Series(arr[:, k:n - k].mean(axis=1), index=P.index)
    else:
        raise ValueError(kind)
    base = members[0]
    return pd.DataFrame({"origin": P.index, "y": base["y"].values,
                         "pred": pred.values, "y_prev": base["y_prev"].values})


DEV_NA = {"rmse": None, "mae": None, "bias": None, "n": 0, "naive_rmse": None,
          "onset_rmse": None, "onset_n": 0, "tracking_big": None, "var_ratio": None,
          "hit1": None, "pi80_cov": None, "pi80_width": None, "pi80_is": None,
          "pi95_cov": None, "pi95_width": None, "pi95_is": None, "pi_n": 0}


def main():
    results_all = load_results()
    reg = json.load(open(os.path.join(BASE, "exp2_registry.json")))
    diag_sets = {e["set"] for e in reg["experiments"] if e.get("diagnostic")}
    results, paired_all, members_out = {}, {}, {}
    for tname in TARGETS:
        ref = pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{tname}.parquet"))
        ref_idx = ref.set_index("origin")
        oos_months = list(ref["origin"])
        assert len(oos_months) == 78, "reference OOS n != 78"
        members, names = [], []
        for sname, res in sorted(results_all.items()):
            r = res.get(tname)
            if r is None or not r.get("candidate"):
                continue
            if r.get("oos", {}).get("n") != 78:
                continue
            if sname in EXCLUDE_SETS or sname in diag_sets:
                continue
            fpath = os.path.join(BASE, f"pred_{sname}_{tname}.parquet")
            if not os.path.isfile(fpath):
                print(f"WARNING: pred file missing for {sname} {tname}, skipping", flush=True)
                continue
            df = pd.read_parquet(fpath)
            di = df.set_index("origin")
            # BU系は 82起源を持つ。公表 OOS は共通 78起源で評価されているため、
            # 参照の 78起源に制限する。制限後の RMSE が公表値と一致することも確認。
            assert set(oos_months).issubset(set(di.index)), f"{sname} {tname} missing ref origins"
            sub = di.loc[oos_months]
            assert np.allclose(sub["y"].values, ref_idx["y"].values, equal_nan=True), \
                f"{sname} {tname} y mismatch vs S3_mh0"
            assert np.allclose(sub["y_prev"].values, ref_idx["y_prev"].values, equal_nan=True), \
                f"{sname} {tname} y_prev mismatch vs S3_mh0"
            m_check = metrics(sub.reset_index())
            assert abs(m_check["rmse"] - r["oos"]["rmse"]) < 1e-6, \
                f"{sname} {tname} restricted RMSE {m_check['rmse']} != published {r['oos']['rmse']}"
            members.append(sub)
            names.append(sname)
        print(f"{tname}: members n={len(members)} (expected {EXPECTED_N[tname]})", flush=True)
        print(f"{tname}: members = {names}", flush=True)
        assert len(members) == EXPECTED_N[tname], \
            f"{tname} member count {len(members)} != expected {EXPECTED_N[tname]}"
        members_out[tname] = names
        for kind, cname in (("mean", "W18_ens_all_mean"),
                            ("median", "W18_ens_all_median"),
                            ("trim", "W18_ens_all_trim")):
            ens = add_intervals(combine(members, kind))
            om = metrics(ens)
            om["onset_sse_share"] = onset_sse_share(ens)
            results.setdefault(cname, {})[tname] = {
                "params": {"ensemble": f"all candidate models ({len(members)} members)",
                           "rule": kind, "members": names},
                "dev": dict(DEV_NA), "oos": om,
                "candidate": False}
            ens.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            print(cname, tname, "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "naive", round(om["naive_rmse"], 4),
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "onset_sse_share", round(om.get("onset_sse_share") or 0, 4), flush=True)
        # paired t vs benchmarks + pairwise among the three arms
        bench = {"0020": f"pred_W6_bu_goodsalpha_{tname}.parquet",
                 "0027": f"pred_W8_claims_v_{tname}.parquet",
                 "S3": f"pred_S3_mh0_{tname}.parquet"}
        arms = {c: pd.read_parquet(os.path.join(BASE, f"pred_{c}_{tname}.parquet"))
                for c in ("W18_ens_all_mean", "W18_ens_all_median", "W18_ens_all_trim")}
        for cname, adf in arms.items():
            for bname, bfile in bench.items():
                paired_all.update(paired(adf, pd.read_parquet(os.path.join(BASE, bfile)),
                                         f"{cname}_vs_{bname}_{tname}"))
        paired_all.update(paired(arms["W18_ens_all_median"], arms["W18_ens_all_mean"],
                                 f"median_vs_mean_{tname}"))
        paired_all.update(paired(arms["W18_ens_all_trim"], arms["W18_ens_all_mean"],
                                 f"trim_vs_mean_{tname}"))
        paired_all.update(paired(arms["W18_ens_all_trim"], arms["W18_ens_all_median"],
                                 f"trim_vs_median_{tname}"))

    json.dump({"results": results, "paired": paired_all, "members": members_out},
              open(os.path.join(BASE, "results_p2_wave18.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave18.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
