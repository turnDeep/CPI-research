# -*- coding: utf-8 -*-
"""第64弾 (改訂9の優先仮説1〜3、すべて診断)。
EXP2-0192 住居ストックギャップ / EXP2-0193 Manheim観測時点ラグ0 vs ラグ1 /
EXP2-0194 締切前変換特徴量による0027残差の予測可能性。
事前固定は PHASE2.md 第64弾セクション。比較基準は据え置き、候補にはしない。
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE = "."
SHARP = [pd.Timestamp(x) for x in
         ["2020-03-01","2020-04-01","2020-05-01","2020-07-01","2021-04-01",
          "2021-07-01","2021-10-01","2022-07-01","2022-10-01"]]

def load_pred(path):
    df = pd.read_parquet(path)
    df["origin"] = pd.to_datetime(df["origin"])
    df = df.set_index("origin").sort_index()
    df["e"] = df["y"] - df["pred"]
    return df

def surprise(x):
    """当月値 - 直前12か月平均 (過去のみ)。第59・60弾と同一。"""
    return x - x.shift(1).rolling(12).mean()

def corr_block(sx, e, months=None):
    d = pd.DataFrame({"sx": sx, "e": e}).dropna()
    if months is not None:
        d = d.loc[d.index.intersection(months)]
    out = {"n": int(len(d))}
    if len(d) >= 3:
        out["corr"] = float(np.corrcoef(d["sx"], d["e"])[0, 1])
        out["slope"] = float(np.cov(d["sx"], d["e"], ddof=0)[0, 1] / np.var(d["sx"]))
    sh = d.loc[d.index.intersection(SHARP)]
    no = d.drop(index=sh.index, errors="ignore")
    out["corr_sharp"] = float(np.corrcoef(sh["sx"], sh["e"])[0, 1]) if len(sh) >= 3 else None
    out["corr_normal"] = float(np.corrcoef(no["sx"], no["e"])[0, 1]) if len(no) >= 3 else None
    out["sharp_n"] = int(len(sh))
    out["sharp_sign_agree"] = int((np.sign(sh["sx"]) == np.sign(sh["e"])).sum()) if len(sh) else 0
    return out

def dmse_block(z, e):
    d = pd.DataFrame({"z": z, "e": e}).dropna()
    zz, ee = d["z"].values, d["e"].values
    dmse = float(np.mean(zz**2) - 2 * np.mean(ee * zz))
    base = float(np.sqrt(np.mean(ee**2)))
    new = float(np.sqrt(np.mean((ee - zz)**2)))
    dd = ee**2 - (ee - zz)**2
    t = float(np.mean(dd) / (np.std(dd, ddof=1) / np.sqrt(len(dd)))) if len(dd) > 2 else None
    p = float(2 * (1 - stats.t.cdf(abs(t), len(dd) - 1))) if t is not None else None
    return {"n": int(len(d)), "Ez2": float(np.mean(zz**2)), "Eez": float(np.mean(ee * zz)),
            "dmse": dmse, "rmse_base": base, "rmse_new": new, "paired_t": t, "paired_p": p}

oos = load_pred(f"{BASE}/pred_W8_claims_v_core.parquet")
dev = load_pred(f"{BASE}/pred_W8_claims_v_core_dev.parquet")
e27, e_dev = oos["e"], dev["e"]
assert abs(np.sqrt(np.mean(e27**2)) - 0.1497227502092502) < 1e-9, "OOS RMSE reproduction"
assert len(e27) == 78 and len(e_dev) == 144

panel = pd.read_parquet(f"{BASE}/panel_p2.parquet")
panel.index = pd.to_datetime(panel.index)
ppi = pd.read_parquet(f"{BASE}/ppi_deadline_vint.parquet")
ppi.index = pd.to_datetime(ppi.index)
fi = pd.read_csv(f"{BASE}/firstrel_items.csv", index_col=0, parse_dates=True)
shelter = fi["fr_shelter"]
zori_f = pd.read_parquet(f"{BASE}/zori_features.parquet")
zori_f.index = pd.to_datetime(zori_f.index)
# ZORI参照月の前月比: zori__mom (対象月 s) = 参照月 s-1 の mom → index を1か月戻す
ref_mom = zori_f["zori__mom"].copy()
ref_mom.index = ref_mom.index - pd.DateOffset(months=1)
ref_mom = ref_mom.sort_index()
diff = (ref_mom - shelter).sort_index()
gap12 = diff.rolling(12).sum().shift(1)  # 対象月 t: 直前12か月 (t-12..t-1) の累積乖離
shelter_sx = surprise(shelter)

res = {"wave": 64, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                    "core": "EXP2-0027", "core_oos": 0.1497},
       "note": "All diagnostic (revision 9 hypotheses 1-3). No candidate, no adoption. "
               "Surprise = value - trailing 12m mean (past only), same as waves 59-60."}

# ---------- EXP2-0192 住居ストックギャップ ----------
dev_win = pd.date_range("2016-01-01", "2019-12-01", freq="MS")
item_dev = corr_block(gap12, shelter_sx, months=dev_win)
item_oos = corr_block(gap12, shelter_sx, months=oos.index)
kappa_dev = item_dev.get("slope")
z192 = 0.426 * kappa_dev * gap12
core192 = dmse_block(z192, e27)
guide192 = bool(item_oos.get("corr", 0) >= 0.3 and kappa_dev is not None
                and item_oos.get("slope", 0) * kappa_dev > 0 and core192["dmse"] < 0)
res["EXP2-0192"] = {"gap12_item_dev": item_dev, "gap12_item_oos": item_oos,
                    "kappa_dev": kappa_dev, "core_correction": core192,
                    "guide_pass": guide192,
                    "gap12_oos_stats": {"mean": float(gap12.reindex(oos.index).mean()),
                                        "sd": float(gap12.reindex(oos.index).std()),
                                        "min": float(gap12.reindex(oos.index).min()),
                                        "max": float(gap12.reindex(oos.index).max())}}

# ---------- EXP2-0193 Manheim ラグ0 vs ラグ1 ----------
mh_l1 = panel["mh0__mom_l1"]
mh_l0 = panel["mh0__mom"]
sx_l1, sx_l0 = surprise(mh_l1), surprise(mh_l0)
chk = corr_block(sx_l1, e27)
assert abs(chk["corr"] - 0.154) < 0.01, f"wave60 mh0_l1 reproduction failed: {chk['corr']}"
b_l1 = corr_block(sx_l1, e27); b_l0 = corr_block(sx_l0, e27)
b_l1_dev = corr_block(sx_l1, e_dev); b_l0_dev = corr_block(sx_l0, e_dev)
guide193 = bool(b_l0.get("corr", 0) >= b_l1.get("corr", 0) + 0.10
                and (b_l0.get("corr_normal") or -1) > 0)
res["EXP2-0193"] = {"lag1_oos": b_l1, "lag0_oos": b_l0,
                    "lag1_dev_ref": b_l1_dev, "lag0_dev_ref": b_l0_dev,
                    "guide_pass": guide193,
                    "check_wave60_lag1_corr": chk["corr"]}

# ---------- EXP2-0194 残差の予測可能性 ----------
feats = pd.DataFrame(index=panel.index)
feats["x1_mh_sx"] = sx_l1
feats["x2_abs_mh_sx"] = sx_l1.abs()
feats["x3_ppi_air_sx"] = surprise(ppi["ppi_air__mom_l1"])
feats["x4_ppi_hot_sx"] = surprise(ppi["ppi_hot__mom_l1"])
feats["x5_gap12"] = gap12
cols = list(feats.columns)
tr = feats.join(e_dev.rename("e"), how="inner").dropna()
tr = tr.loc["2016-01-01":"2019-12-01"]
sc = StandardScaler().fit(tr[cols])
model = Ridge(alpha=10.0).fit(sc.transform(tr[cols]), tr["e"].values)
ins_corr = float(np.corrcoef(model.predict(sc.transform(tr[cols])), tr["e"].values)[0, 1])
te = feats.join(e27.rename("e"), how="inner").dropna()
ehat = pd.Series(model.predict(sc.transform(te[cols])), index=te.index)
z194 = ehat
core194 = dmse_block(z194, e27)
corr194 = float(np.corrcoef(ehat.values, te["e"].values)[0, 1])
# |ê| 三分位
q = np.quantile(np.abs(ehat.values), [1/3, 2/3])
grp = np.where(np.abs(ehat.values) <= q[0], "low", np.where(np.abs(ehat.values) <= q[1], "mid", "high"))
terc = {}
for g in ["low", "mid", "high"]:
    m = grp == g
    zz, ee = ehat.values[m], te["e"].values[m]
    terc[g] = {"n": int(m.sum()), "mean_abs_e": float(np.mean(np.abs(ee))),
               "dmse": float(np.mean(zz**2) - 2 * np.mean(ee * zz)),
               "corr": float(np.corrcoef(zz, ee)[0, 1]) if m.sum() >= 3 else None}
sh_m = te.index.isin(SHARP)
dmse_sh = float(np.mean(ehat.values[sh_m]**2) - 2 * np.mean(te["e"].values[sh_m] * ehat.values[sh_m]))
dmse_no = float(np.mean(ehat.values[~sh_m]**2) - 2 * np.mean(te["e"].values[~sh_m] * ehat.values[~sh_m]))
guide194 = bool(corr194 >= 0.25 and core194["dmse"] < 0)
res["EXP2-0194"] = {"train_n": int(len(tr)), "train_window": [str(tr.index.min().date()), str(tr.index.max().date())],
                    "dev_insample_corr_ref": ins_corr, "coef": {c: float(v) for c, v in zip(cols, model.coef_)},
                    "intercept": float(model.intercept_), "oos_n": int(len(te)),
                    "corr_oos": corr194, "core_correction": core194,
                    "terciles_by_abs_ehat": terc,
                    "dmse_sharp": dmse_sh, "dmse_normal": dmse_no,
                    "guide_pass": guide194}

json.dump(res, open(f"{BASE}/results_p2_wave64.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
