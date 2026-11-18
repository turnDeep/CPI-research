"""第88弾 (EXP2-0238、診断): ミシガン補正の反応を上昇・低下で分ける。
仕様は PHASE2.md 第88弾事前固定のとおり。0233 と同一の x・ゲート・学習ペア・
最低24ペア・等重みのまま、β を符号別 (x>0 / x<0) に推定する。
その符号の過去ペアが10件未満なら 0233 のプール β にフォールバックする。
同一スクリプト内のプール版が wave83_monthly.csv と全行一致することを assert する。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.expanduser("~/workspace/cpi-research/phase2/extensions/michigan_asof_20261117")
MIN_SIDE = 10

snap = json.load(open(os.path.join(EXT, "release_snapshots.json")))
recs = {}
for r in snap["release_records"]:
    m = pd.Timestamp(r["observation_date"])
    x = float(r["value"]) - float(r["previous_value_same_report"])
    assert abs(x - float(r["x"])) < 1e-9, (m, x, r["x"])
    avail = pd.Timestamp(r["report_date"]) + pd.Timedelta(days=28)
    assert avail == pd.Timestamp(r["conservative_available_date"]), (m, avail)
    recs[m] = dict(x=x, report_date=pd.Timestamp(r["report_date"]), avail=avail)
assert len(recs) == 82, len(recs)

met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"), parse_dates=["month", "origin_date", "cpi_release_date"])
oos = met[met["in_oos78"] == True].copy().sort_values("month").reset_index(drop=True)  # noqa: E712
assert len(oos) == 78, len(oos)

rows = []
pairs = []  # (x_s, e_s, cpi_release_s)
n_fallback = 0
for _, row in oos.iterrows():
    t = row["month"]
    origin = row["origin_date"]
    rep = recs.get(t - pd.DateOffset(months=1))
    x = rep["x"] if rep else np.nan
    gate_ok = bool(rep) and rep["avail"] < origin
    train = [(xs, es) for (xs, es, rel) in pairs if rel < origin]
    beta_pool = beta_used = np.nan
    beta_pos = beta_neg = np.nan
    n_pos = n_neg = 0
    z = 0.0
    z_pool = 0.0
    active = False
    used = ""
    if gate_ok and len(train) >= 24:
        sx = np.array([p[0] for p in train]); se = np.array([p[1] for p in train])
        beta_pool = float((sx * se).sum() / (sx * sx).sum())
        z_pool = beta_pool * x
        pos = sx > 0; neg = sx < 0
        n_pos = int(pos.sum()); n_neg = int(neg.sum())
        if n_pos > 0:
            beta_pos = float((sx[pos] * se[pos]).sum() / (sx[pos] * sx[pos]).sum())
        if n_neg > 0:
            beta_neg = float((sx[neg] * se[neg]).sum() / (sx[neg] * sx[neg]).sum())
        if x > 0:
            if n_pos >= MIN_SIDE:
                beta_used = beta_pos; used = "pos"
            else:
                beta_used = beta_pool; used = "pool_fallback"; n_fallback += 1
        elif x < 0:
            if n_neg >= MIN_SIDE:
                beta_used = beta_neg; used = "neg"
            else:
                beta_used = beta_pool; used = "pool_fallback"; n_fallback += 1
        else:
            beta_used = beta_pool; used = "x_zero"
        z = beta_used * x if x != 0 else 0.0
        active = True
    pred = float(row["pred_0027_core"]); y = float(row["y_core_first"]); e = float(row["e27"])
    rows.append(dict(month=t.strftime("%Y-%m"), origin_date=origin.strftime("%Y-%m-%d"),
                     report_month=(t - pd.DateOffset(months=1)).strftime("%Y-%m"),
                     report_date=rep["report_date"].strftime("%Y-%m-%d") if rep else "",
                     available_date=rep["avail"].strftime("%Y-%m-%d") if rep else "",
                     margin_days=int((origin - rep["avail"]).days) if rep else None,
                     gate_ok=gate_ok, x=x, train_n=len(train),
                     n_pos=n_pos, n_neg=n_neg, beta_pool=beta_pool,
                     beta_pos=beta_pos, beta_neg=beta_neg, beta_used=beta_used, used=used,
                     active=active, z=z, z_pool=z_pool, pred27=pred, y=y, e27=e,
                     pred_corrected=pred + z, e_corrected=e - z,
                     pred_corrected_pool=pred + z_pool,
                     naive=float(row["naive_prev_core"])))
    if gate_ok:
        pairs.append((x, e, row["cpi_release_date"]))
df = pd.DataFrame(rows)

# --- 対照照合: プール版が wave83_monthly.csv と全行一致 ---
w83 = pd.read_csv(os.path.join(BASE, "wave83_monthly.csv"))
m = df.set_index("month").join(w83.set_index("month")[["x", "beta", "z", "pred_corrected"]], rsuffix="_83", how="inner")
assert len(m) == 78, len(m)
def md(a, b):
    return float(np.nanmax(np.abs(m[a].to_numpy(float) - m[b].to_numpy(float))))
ctrl = {"n_rows": int(len(m)),
        "max_abs_diff_x": md("x", "x_83"),
        "max_abs_diff_beta_active": float(np.nanmax(np.abs(
            m.loc[m["active"], "beta_pool"].to_numpy(float) - m.loc[m["active"], "beta"].to_numpy(float)))),
        "max_abs_diff_z_pool": md("z_pool", "z_83"),
        "max_abs_diff_pred_corrected_pool": md("pred_corrected_pool", "pred_corrected_83")}
assert ctrl["max_abs_diff_x"] < 1e-12 and ctrl["max_abs_diff_z_pool"] < 1e-12, ctrl

def agg(d, label):
    e = d["e27"].to_numpy(); ec = d["e_corrected"].to_numpy(); z = d["z"].to_numpy()
    dloss = ec**2 - e**2
    if len(d) > 1 and dloss.std(ddof=1) > 0:
        tt = stats.ttest_1samp(dloss, 0.0); t_stat, t_p = float(tt.statistic), float(tt.pvalue)
    else:
        t_stat, t_p = 0.0, 1.0
    return dict(label=label, n=int(len(d)), active_n=int(d["active"].sum()),
                baseline_rmse=float(np.sqrt((e**2).mean())), corrected_rmse=float(np.sqrt((ec**2).mean())),
                naive_rmse=float(np.sqrt(((d["y"] - d["naive"])**2).mean())),
                delta_mse=float(dloss.mean()), mean_z2=float((z**2).mean()),
                minus2_mean_ez=float(-2 * (e * z).mean()),
                identity_resid=float(dloss.mean() - ((z**2).mean() - 2 * (e * z).mean())),
                paired_t=t_stat, paired_p=t_p,
                improved_months=int((dloss < 0).sum()), worsened_months=int((dloss > 0).sum()))

# 0233 との記述比較 (二乗損失差、判定には使わない)
e = df["e27"].to_numpy(); ec = df["e_corrected"].to_numpy()
ec83 = (df["y"] - df["pred_corrected_pool"]).to_numpy()
dloss_vs233 = ec**2 - ec83**2
tt = stats.ttest_1samp(dloss_vs233, 0.0)
vs233 = dict(mean_dloss=float(dloss_vs233.mean()), t=float(tt.statistic), p=float(tt.pvalue),
             rmse_0233=float(np.sqrt((ec83**2).mean())), rmse_this=float(np.sqrt((ec**2).mean())))

act = df[df["active"]]
res = {"experiment": "EXP2-0238", "wave": 88, "diagnostic": True,
       "set": "W88_umcsent_asof_delta_signsplit",
       "control_check_vs_0233": ctrl,
       "gate": {"rule": "report_date + 28 days < origin", "all_pass": bool(df["gate_ok"].all()),
                "min_margin_days": int(df["margin_days"].min())},
       "min_side_pairs": MIN_SIDE,
       "n_fallback_months": int(n_fallback),
       "used_counts": {k: int(v) for k, v in act["used"].value_counts().items()},
       "beta_pos_first_active": float(act["beta_pos"].iloc[0]), "beta_pos_last": float(act["beta_pos"].iloc[-1]),
       "beta_neg_first_active": float(act["beta_neg"].iloc[0]), "beta_neg_last": float(act["beta_neg"].iloc[-1]),
       "corr_x_e27": float(np.corrcoef(df["x"], df["e27"])[0, 1]),
       "vs_0233_descriptive": vs233,
       "all": agg(df, "all78"),
       "active": agg(df[df["active"]], "active54"),
       "late2023_on": agg(df[df["month"] >= "2023-01"], "late2023_on"),
       "early2020_2022": agg(df[df["month"] < "2023-01"], "early2020_2022"),
       "yearly": {y: agg(g, y) for y, g in df.groupby(df["month"].str[:4])}}

df.to_csv(os.path.join(BASE, "wave88_monthly.csv"), index=False)
json.dump(res, open(os.path.join(BASE, "results_p2_wave88.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["control_check_vs_0233", "n_fallback_months", "used_counts",
                                      "beta_pos_first_active", "beta_pos_last",
                                      "beta_neg_first_active", "beta_neg_last",
                                      "vs_0233_descriptive", "all", "active", "late2023_on", "early2020_2022"]},
                 ensure_ascii=False, indent=1))
print({y: (round(v["baseline_rmse"], 4), round(v["corrected_rmse"], 4)) for y, v in res["yearly"].items()})
