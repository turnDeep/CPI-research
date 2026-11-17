"""第86弾 (EXP2-0236、診断): 2020年以前の学習ペアを追加したミシガン補正。
仕様は PHASE2.md 第86弾事前固定と GitHub 登録 phase2/experiments/EXP2-0236.md
(commit eb33cdb) のとおり。0233 と同一の x・ゲート・係数式・最低24ペアのまま、
学習集合に 2008-01〜2019-12 の DEV 残差ペア (保存済み 0027 DEV予測による e27)
だけを追加する。DEV ペアの利用条件は s<t かつ s の CPI 公表日 < 現在の origin
かつ確報 avail (報告日+28日) < 現在の origin。欠測した報告は学習から除外する。
同一スクリプト内の DEV なし版が wave83_monthly.csv と全行一致すること
(最大差 <1e-12) を assert する。DEV ペアが 0 件の場合は補正結果を計算しない。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.expanduser("~/workspace/cpi-research/phase2")
EXT = os.path.join(RESEARCH, "extensions/michigan_asof_20261117")
EXT_DEV = os.path.join(RESEARCH, "extensions/michigan_asof_dev_20261117")
PY = os.path.expanduser("~/workspace/sp500-daily/venv/bin/python")


def load_snapshots(path, expect_n):
    snap = json.load(open(path))
    recs = {}
    for r in snap["release_records"]:
        m = pd.Timestamp(r["observation_date"])
        x = float(r["value"]) - float(r["previous_value_same_report"])
        assert abs(x - float(r["x"])) < 1e-9, (m, x, r["x"])
        avail = pd.Timestamp(r["report_date"]) + pd.Timedelta(days=28)
        assert avail == pd.Timestamp(r["conservative_available_date"]), (m, avail)
        recs[m] = dict(x=x, report_date=pd.Timestamp(r["report_date"]), avail=avail,
                       value=float(r["value"]), prev=float(r["previous_value_same_report"]),
                       url=r.get("report_url", ""))
    assert len(recs) == expect_n, (path, len(recs), expect_n)
    return recs


# --- 入力1: 既存の公式確報スナップショット (82本、2019-12〜2026-09) ---
recs = load_snapshots(os.path.join(EXT, "release_snapshots.json"), 82)

# --- 入力2: DEV 期の公式確報スナップショット (2007-12〜2019-11) ---
snap_dev_path = os.path.join(EXT_DEV, "release_snapshots_dev.json")
snap_dev = json.load(open(snap_dev_path))
dev_recs = {}
for r in snap_dev["release_records"]:
    m = pd.Timestamp(r["observation_date"])
    x = float(r["value"]) - float(r["previous_value_same_report"])
    assert abs(x - float(r["x"])) < 1e-9, (m, x, r["x"])
    avail = pd.Timestamp(r["report_date"]) + pd.Timedelta(days=28)
    assert avail == pd.Timestamp(r["conservative_available_date"]), (m, avail)
    dev_recs[m] = dict(x=x, report_date=pd.Timestamp(r["report_date"]), avail=avail,
                       value=float(r["value"]), prev=float(r["previous_value_same_report"]),
                       url=r.get("report_url", ""))

# --- 入力3: ローカルの月別誤差表 (正解・0027予測・origin・公表日) ---
met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"),
                  parse_dates=["month", "origin_date", "cpi_release_date"])
oos = met[met["in_oos78"] == True].copy().sort_values("month").reset_index(drop=True)  # noqa: E712
assert len(oos) == 78, len(oos)
assert abs(float(np.sqrt(((oos["y_core_first"] - oos["pred_0027_core"]) ** 2).mean()))
           - 0.1497227502092502) < 1e-12

# --- 入力4: 保存済み 0027 DEV 予測 (144行、2008-01〜2019-12) ---
dev = pd.read_csv(os.path.join(BASE, "pred_W8_claims_v_core_dev.csv"), parse_dates=["origin"])
assert len(dev) == 144, len(dev)
assert dev["origin"].min() == pd.Timestamp("2008-01-01")
assert dev["origin"].max() == pd.Timestamp("2019-12-01")
assert bool(pd.to_datetime(dev["origin"]).is_monotonic_increasing)
dev_rmse = float(np.sqrt(((dev["y"] - dev["pred"]) ** 2).mean()))
assert abs(dev_rmse - 0.08118300543802125) < 1e-12, dev_rmse
assert bool((dev["y_prev"].values[1:] == dev["y"].values[:-1]).all())

# --- 入力5: 過去の CPI 公表日・origin 日 ---
rd = pd.read_csv(os.path.join(BASE, "release_dates2.csv"),
                 parse_dates=["month", "cpi_bls", "cpi_alfred", "origin_date"])
rd = rd.set_index("month")

# --- DEV 学習ペアの構築 (欠測した報告は除外) ---
dev_months = pd.date_range("2008-01-01", "2019-12-01", freq="MS")
missing_reports = []
dev_pairs = []
for s in dev_months:
    rep = dev_recs.get(s - pd.DateOffset(months=1))
    if rep is None:
        missing_reports.append((s - pd.DateOffset(months=1)).strftime("%Y-%m"))
        continue
    row = dev[dev["origin"] == s]
    assert len(row) == 1, s
    row = row.iloc[0]
    rel = rd.loc[s, "cpi_bls"]
    org = rd.loc[s, "origin_date"]
    assert pd.notna(rel) and pd.notna(org), s
    dev_pairs.append(dict(s=s, x=rep["x"], e=float(row["y"] - row["pred"]),
                          release=rel, avail=rep["avail"], origin=org,
                          report_date=rep["report_date"]))

audit = {
    "n_dev_reports": len(dev_recs),
    "n_dev_pairs": len(dev_pairs),
    "missing_report_months": missing_reports,
    "dev_rmse": dev_rmse,
    "dev_pairs_avail_before_own_origin": bool(all(p["avail"] < p["origin"] for p in dev_pairs)),
    "min_margin_avail_to_own_origin_days": int(min((p["origin"] - p["avail"]).days for p in dev_pairs)) if dev_pairs else None,
    "min_margin_avail_to_2020_01_origin_days": int(min(
        (pd.Timestamp("2020-02-12") - p["avail"]).days for p in dev_pairs)) if dev_pairs else None,
}

if len(dev_pairs) == 0:
    res = {"experiment": "EXP2-0236", "wave": 86, "diagnostic": True,
           "set": "W86_umcsent_asof_delta_devpairs",
           "registration_commit": "eb33cdb29dd522e3f4df05c8d428377718248d18",
           "status": "no_dev_pairs_verified",
           "dev_audit": audit,
           "note": "確認済み DEV ペアが 0 件のため、仕様の欠測条項により補正結果を計算しない。"}
    json.dump(res, open(os.path.join(BASE, "results_p2_wave86.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    raise SystemExit(0)

# --- 補正の逐次計算 (DEV ペア + OOS ペアの拡大型) ---
rows = []
pairs_oos = []  # (x_s, e_s, cpi_release_s)
for _, row in oos.iterrows():
    t = row["month"]
    origin = row["origin_date"]
    rep = recs.get(t - pd.DateOffset(months=1))
    x = rep["x"] if rep else np.nan
    gate_ok = bool(rep) and rep["avail"] < origin
    train_dev = [p for p in dev_pairs if p["s"] < t and p["release"] < origin and p["avail"] < origin]
    train_oos = [(xs, es) for (xs, es, rel) in pairs_oos if rel < origin]
    train = [(p["x"], p["e"]) for p in train_dev] + train_oos
    beta = np.nan
    z = 0.0
    active = False
    if gate_ok and len(train) >= 24:
        sx = np.array([p[0] for p in train]); se = np.array([p[1] for p in train])
        beta = float((sx * se).sum() / (sx * sx).sum())
        z = beta * x
        active = True
    # 対照: DEV なし版 (0233 と同一式)
    beta0 = np.nan
    z0 = 0.0
    if gate_ok and len(train_oos) >= 24:
        sx = np.array([p[0] for p in train_oos]); se = np.array([p[1] for p in train_oos])
        beta0 = float((sx * se).sum() / (sx * sx).sum())
        z0 = beta0 * x
    pred = float(row["pred_0027_core"]); y = float(row["y_core_first"]); e = float(row["e27"])
    rows.append(dict(month=t.strftime("%Y-%m"), origin_date=origin.strftime("%Y-%m-%d"),
                     report_month=(t - pd.DateOffset(months=1)).strftime("%Y-%m"),
                     report_date=rep["report_date"].strftime("%Y-%m-%d") if rep else "",
                     available_date=rep["avail"].strftime("%Y-%m-%d") if rep else "",
                     margin_days=int((origin - rep["avail"]).days) if rep else None,
                     gate_ok=gate_ok, x=x, train_n=len(train), train_n_dev=len(train_dev),
                     train_n_oos=len(train_oos),
                     beta=beta, active=active, z=z, pred27=pred, y=y, e27=e,
                     pred_corrected=pred + z, e_corrected=e - z,
                     beta_control=beta0, z_control=z0, pred_control=pred + z0,
                     e_control=e - z0,
                     naive=float(row["naive_prev_core"])))
    if gate_ok:
        pairs_oos.append((x, e, row["cpi_release_date"]))
df = pd.DataFrame(rows)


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


def paired_vs(d, col_e):
    """(未使用: 0233比較は下の dloss_233 で直接計算する。念のため残す。)"""
    dloss = d[col_e].to_numpy()**2 - d["e27"].to_numpy()**2
    if len(d) > 1 and dloss.std(ddof=1) > 0:
        tt = stats.ttest_1samp(dloss, 0.0)
        return dict(mean_sq_loss_diff=float(dloss.mean()), t=float(tt.statistic), p=float(tt.pvalue))
    return dict(mean_sq_loss_diff=float(dloss.mean()), t=0.0, p=1.0)


# --- 対照 (0233) の再現照合 ---
w83 = pd.read_csv(os.path.join(BASE, "wave83_monthly.csv"))
m = df.set_index("month").join(w83.set_index("month")[["beta", "z", "pred_corrected"]],
                               rsuffix="_w83", how="inner")
assert len(m) == 78, len(m)
mask_beta = m["beta_control"].notna() & m["beta_w83"].notna()
control_check = {
    "n_rows": int(len(m)),
    "n_beta_compared": int(mask_beta.sum()),
    "max_abs_diff_beta_active": float(np.nanmax(np.abs(
        m.loc[mask_beta, "beta_control"].to_numpy(float)
        - m.loc[mask_beta, "beta_w83"].to_numpy(float)))) if mask_beta.sum() else 0.0,
    "max_abs_diff_z": float(np.nanmax(np.abs(m["z_control"].to_numpy(float) - m["z_w83"].to_numpy(float)))),
    "max_abs_diff_pred_corrected": float(np.nanmax(np.abs(
        m["pred_control"].to_numpy(float) - m["pred_corrected_w83"].to_numpy(float)))),
}
assert control_check["max_abs_diff_beta_active"] < 1e-12, control_check
assert control_check["max_abs_diff_z"] < 1e-12, control_check
assert control_check["max_abs_diff_pred_corrected"] < 1e-12, control_check

res = {"experiment": "EXP2-0236", "wave": 86, "diagnostic": True,
       "set": "W86_umcsent_asof_delta_devpairs",
       "registration_commit": "eb33cdb29dd522e3f4df05c8d428377718248d18",
       "control": "EXP2-0233",
       "gate": {"rule": "report_date + 28 days < origin; training pair: s<t, CPI release of s < origin, avail < origin",
                "all_pass": bool(df["gate_ok"].all()),
                "min_margin_days": int(df["margin_days"].min())},
       "dev_audit": audit,
       "corr_x_e27": float(np.corrcoef(df["x"], df["e27"])[0, 1]),
       "all": agg(df, "all78"),
       "active": agg(df[df["active"]], "active"),
       "early2020_2021": agg(df[df["month"] < "2022-01"], "early2020_2021"),
       "late2022_on": agg(df[df["month"] >= "2022-01"], "late2022_on"),
       "yearly": {y: agg(g, y) for y, g in df.groupby(df["month"].str[:4])},
       "control_check": control_check,
       "train_n_2020_01": dict(dev=int(df.loc[df["month"] == "2020-01", "train_n_dev"].iloc[0]),
                               oos=int(df.loc[df["month"] == "2020-01", "train_n_oos"].iloc[0]),
                               total=int(df.loc[df["month"] == "2020-01", "train_n"].iloc[0]),
                               active=bool(df.loc[df["month"] == "2020-01", "active"].iloc[0]))}
# 対0233の二乗損失差 (0236補正後 − 0233補正後) を別途計算する
dloss_233 = df["e_corrected"].to_numpy()**2 - df["e_control"].to_numpy()**2
if len(df) > 1 and dloss_233.std(ddof=1) > 0:
    tt = stats.ttest_1samp(dloss_233, 0.0)
    res["vs_0233"] = dict(mean_sq_loss_diff=float(dloss_233.mean()),
                          t=float(tt.statistic), p=float(tt.pvalue),
                          corrected_rmse_0236=float(np.sqrt((df["e_corrected"] ** 2).mean())),
                          corrected_rmse_0233=float(np.sqrt((df["e_control"] ** 2).mean())))
else:
    res["vs_0233"] = dict(mean_sq_loss_diff=float(dloss_233.mean()), t=0.0, p=1.0,
                          corrected_rmse_0236=float(np.sqrt((df["e_corrected"] ** 2).mean())),
                          corrected_rmse_0233=float(np.sqrt((df["e_control"] ** 2).mean())))

df.to_csv(os.path.join(BASE, "wave86_monthly.csv"), index=False)
json.dump(res, open(os.path.join(BASE, "results_p2_wave86.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["gate", "dev_audit", "corr_x_e27", "all", "active",
                                      "early2020_2021", "late2022_on", "vs_0233",
                                      "control_check", "train_n_2020_01"]}, ensure_ascii=False, indent=1))
print({y: (round(v["baseline_rmse"], 4), round(v["corrected_rmse"], 4)) for y, v in res["yearly"].items()})
