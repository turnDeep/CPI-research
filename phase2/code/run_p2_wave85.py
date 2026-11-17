"""第85弾 (EXP2-0235、診断): EXP2-0233 の補正係数推定への正則化 (縮小) の追加。
PHASE2.md 第85弾事前固定のとおり。0233 との差は β の推定だけ:
β_t = Σxe / (Σx² + n_t λ)、λ=10 固定 ((1/n)Σ(e−βx)² + λβ² の最小化解)。
等重み (第84弾の時間重みは入れない)。
同一スクリプト内の λ=0 版が wave83_monthly.csv と全行一致することを assert する。
既存 OOS は選定使用済みであり探索結果として扱う。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.expanduser("~/workspace/cpi-research/phase2/extensions/michigan_asof_20261117")
LAMBDA = 10.0

snap = json.load(open(os.path.join(EXT, "release_snapshots.json")))
recs = {}
for r in snap["release_records"]:
    m = pd.Timestamp(r["observation_date"])
    x = float(r["value"]) - float(r["previous_value_same_report"])
    assert abs(x - float(r["x"])) < 1e-9
    avail = pd.Timestamp(r["report_date"]) + pd.Timedelta(days=28)
    assert avail == pd.Timestamp(r["conservative_available_date"])
    recs[m] = dict(x=x, avail=avail)
assert len(recs) == 82

met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"), parse_dates=["month", "origin_date", "cpi_release_date"])
oos = met[met["in_oos78"] == True].copy().sort_values("month").reset_index(drop=True)  # noqa: E712
assert len(oos) == 78

rows = []
pairs = []  # (month_s, x_s, e_s, cpi_release_s)
for _, row in oos.iterrows():
    t = row["month"]; origin = row["origin_date"]
    rep = recs.get(t - pd.DateOffset(months=1))
    x = rep["x"] if rep else np.nan
    gate_ok = bool(rep) and rep["avail"] < origin
    train = [(ms, xs, es) for (ms, xs, es, rel) in pairs if rel < origin]
    beta_eq = beta_rg = np.nan; z_eq = z_rg = 0.0; active = False; kappa = np.nan
    if gate_ok and len(train) >= 24:
        sx = np.array([p[1] for p in train]); se = np.array([p[2] for p in train])
        sxx = float((sx * sx).sum()); sxe = float((sx * se).sum()); n = len(train)
        beta_eq = sxe / sxx
        beta_rg = sxe / (sxx + n * LAMBDA)
        kappa = sxx / (sxx + n * LAMBDA)
        z_eq = beta_eq * x; z_rg = beta_rg * x
        active = True
    pred = float(row["pred_0027_core"]); y = float(row["y_core_first"]); e = float(row["e27"])
    rows.append(dict(month=t.strftime("%Y-%m"), gate_ok=gate_ok, x=x, train_n=len(train),
                     beta_eq=beta_eq, beta_ridge=beta_rg, kappa=kappa, active=active,
                     z_eq=z_eq, z_ridge=z_rg, pred27=pred, y=y, e27=e,
                     pred_ridge=pred + z_rg, e_ridge=e - z_rg, e_eq=e - z_eq,
                     naive=float(row["naive_prev_core"])))
    if gate_ok:
        pairs.append((t, x, e, row["cpi_release_date"]))
df = pd.DataFrame(rows)

# 対照照合: λ=0 版は第83弾の保存と全行一致すること
w83 = pd.read_csv(os.path.join(BASE, "wave83_monthly.csv"))
mm = df.set_index("month").join(w83.set_index("month")[["z"]], how="inner")
assert len(mm) == 78
ctrl_diff = float(np.max(np.abs(mm["z_eq"].to_numpy(float) - mm["z"].to_numpy(float))))
assert ctrl_diff < 1e-12, ctrl_diff

def agg(d, label):
    e = d["e27"].to_numpy(); ec = d["e_ridge"].to_numpy(); z = d["z_ridge"].to_numpy()
    dloss = ec**2 - e**2
    tt = stats.ttest_1samp(dloss, 0.0) if len(d) > 1 and dloss.std(ddof=1) > 0 else None
    return dict(label=label, n=int(len(d)), active_n=int(d["active"].sum()),
                baseline_rmse=float(np.sqrt((e**2).mean())), corrected_rmse=float(np.sqrt((ec**2).mean())),
                naive_rmse=float(np.sqrt(((d["y"] - d["naive"])**2).mean())),
                delta_mse=float(dloss.mean()), mean_z2=float((z**2).mean()),
                minus2_mean_ez=float(-2 * (e * z).mean()),
                identity_resid=float(dloss.mean() - ((z**2).mean() - 2 * (e * z).mean())),
                paired_t=float(tt.statistic) if tt else 0.0, paired_p=float(tt.pvalue) if tt else 1.0,
                improved_months=int((dloss < 0).sum()), worsened_months=int((dloss > 0).sum()))

# 副次 (記述のみ): 正則化版と等重み版 (0233) の二乗損失差
dl_diff = df["e_ridge"].to_numpy()**2 - df["e_eq"].to_numpy()**2
ttd = stats.ttest_1samp(dl_diff, 0.0)
act = df[df["active"]]
kappa_stats = dict(min=float(act["kappa"].min()), median=float(act["kappa"].median()), max=float(act["kappa"].max()),
                   first=float(act["kappa"].iloc[0]), last=float(act["kappa"].iloc[-1]))

res = {"experiment": "EXP2-0235", "wave": 85, "diagnostic": True,
       "set": "W85_umcsent_asof_delta_ridge",
       "design_change_vs_0233": "beta estimation only: ridge shrinkage beta = Sxe/(Sxx + n*lambda), lambda=10 fixed, equal weights",
       "control_check": {"max_abs_diff_z_lambda0_vs_wave83": ctrl_diff},
       "kappa": kappa_stats,
       "vs_0233_descriptive": {"mean_sq_loss_diff_ridge_minus_eq": float(dl_diff.mean()),
                               "t": float(ttd.statistic), "p": float(ttd.pvalue),
                               "rmse_eq_all": float(np.sqrt((df["e_eq"]**2).mean())),
                               "rmse_ridge_all": float(np.sqrt((df["e_ridge"]**2).mean()))},
       "all": agg(df, "all78"),
       "active": agg(df[df["active"]], "active54"),
       "late2023_on": agg(df[df["month"] >= "2023-01"], "late2023_on"),
       "early2020_2022": agg(df[df["month"] < "2023-01"], "early2020_2022"),
       "yearly": {y: agg(g, y) for y, g in df.groupby(df["month"].str[:4])}}

df.drop(columns=["e_eq"]).to_csv(os.path.join(BASE, "wave85_monthly.csv"), index=False)
json.dump(res, open(os.path.join(BASE, "results_p2_wave85.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["control_check", "kappa", "vs_0233_descriptive", "all", "active", "late2023_on"]}, ensure_ascii=False, indent=1))
print({y: (round(v["baseline_rmse"], 4), round(v["corrected_rmse"], 4)) for y, v in res["yearly"].items()})
