"""第84弾 (EXP2-0234、診断): EXP2-0233 の補正係数推定への時間重みの追加。
PHASE2.md 第84弾事前固定のとおり。0233 との差は β の推定だけ:
β_t = Σ w x e / Σ w x²、w = 0.5^((t−s の月数)/24) (半減期24か月固定、λ=0)。
同一スクリプト内の等重み版が wave83_monthly.csv と全行一致することを assert する。
既存 OOS は選定使用済みであり探索結果として扱う。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.expanduser("~/workspace/cpi-research/phase2/extensions/michigan_asof_20261117")
HALF_LIFE = 24.0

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
    beta_eq = beta_tw = np.nan; z_eq = z_tw = 0.0; active = False; ess = np.nan
    if gate_ok and len(train) >= 24:
        sx = np.array([p[1] for p in train]); se = np.array([p[2] for p in train])
        ages = np.array([(t.year - p[0].year) * 12 + (t.month - p[0].month) for p in train], dtype=float)
        w = 0.5 ** (ages / HALF_LIFE)
        beta_eq = float((sx * se).sum() / (sx * sx).sum())
        beta_tw = float((w * sx * se).sum() / (w * sx * sx).sum())
        z_eq = beta_eq * x; z_tw = beta_tw * x
        ess = float((w.sum() ** 2) / (w * w).sum())
        active = True
    pred = float(row["pred_0027_core"]); y = float(row["y_core_first"]); e = float(row["e27"])
    rows.append(dict(month=t.strftime("%Y-%m"), gate_ok=gate_ok, x=x, train_n=len(train),
                     beta_eq=beta_eq, beta_tw=beta_tw, ess=ess, active=active,
                     z_eq=z_eq, z_tw=z_tw, pred27=pred, y=y, e27=e,
                     pred_tw=pred + z_tw, e_tw=e - z_tw, e_eq=e - z_eq,
                     naive=float(row["naive_prev_core"])))
    if gate_ok:
        pairs.append((t, x, e, row["cpi_release_date"]))
df = pd.DataFrame(rows)

# 対照照合: 等重み版は第83弾の保存と全行一致すること
w83 = pd.read_csv(os.path.join(BASE, "wave83_monthly.csv"))
mm = df.set_index("month").join(w83.set_index("month")[["z"]], how="inner")
assert len(mm) == 78
ctrl_diff = float(np.max(np.abs(mm["z_eq"].to_numpy(float) - mm["z"].to_numpy(float))))
assert ctrl_diff < 1e-12, ctrl_diff

def agg(d, label):
    e = d["e27"].to_numpy(); ec = d["e_tw"].to_numpy(); z = d["z_tw"].to_numpy()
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

# 副次 (記述のみ): 時間重み版と等重み版 (0233) の二乗損失差
dl_diff = df["e_tw"].to_numpy()**2 - df["e_eq"].to_numpy()**2
ttd = stats.ttest_1samp(dl_diff, 0.0)
last = df[df["active"]].iloc[-1]

res = {"experiment": "EXP2-0234", "wave": 84, "diagnostic": True,
       "set": "W84_umcsent_asof_delta_tw",
       "design_change_vs_0233": "beta estimation only: time weights w=0.5^(age_months/24), lambda=0",
       "control_check": {"max_abs_diff_z_eq_vs_wave83": ctrl_diff},
       "ess_final_active_month": {"month": str(last["month"]), "train_n": int(last["train_n"]), "ess": float(last["ess"])},
       "vs_0233_descriptive": {"mean_sq_loss_diff_tw_minus_eq": float(dl_diff.mean()),
                               "t": float(ttd.statistic), "p": float(ttd.pvalue),
                               "rmse_eq_all": float(np.sqrt((df["e_eq"]**2).mean())),
                               "rmse_tw_all": float(np.sqrt((df["e_tw"]**2).mean()))},
       "all": agg(df, "all78"),
       "active": agg(df[df["active"]], "active54"),
       "late2023_on": agg(df[df["month"] >= "2023-01"], "late2023_on"),
       "early2020_2022": agg(df[df["month"] < "2023-01"], "early2020_2022"),
       "yearly": {y: agg(g, y) for y, g in df.groupby(df["month"].str[:4])}}

df.drop(columns=["e_eq"]).to_csv(os.path.join(BASE, "wave84_monthly.csv"), index=False)
json.dump(res, open(os.path.join(BASE, "results_p2_wave84.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["control_check", "ess_final_active_month", "vs_0233_descriptive", "all", "active", "late2023_on"]}, ensure_ascii=False, indent=1))
print({y: (round(v["baseline_rmse"], 4), round(v["corrected_rmse"], 4)) for y, v in res["yearly"].items()})
