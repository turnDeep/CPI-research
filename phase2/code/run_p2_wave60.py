"""第60弾 (改訂6 段階3): 代理指標の「追加情報」の検証。すべて診断。
- EXP2-0182: 旅行サービス PPI (締切時点ビンテージ・ラグ1) サプライズと 0027 残差の対応
- EXP2-0183: 中古車 Manheim (公表日ゲート済み) サプライズと残差の対応
- EXP2-0184: 住居 ZORI (ラグ1) サプライズと残差の対応
事前固定は PHASE2.md「第60弾の事前固定」参照。サプライズ定義は第59弾と同一
(当月値 - 直前12か月平均、当月を含まない過去のみ)。対象月の CPI 実績は使わない。
代理指標のビンテージ位置づけ (改訂7で訂正): PPI は締切時点ビンテージのラグ1。
Manheim・ZORI は公表時期を制限した現在ビンテージであり、値の後年改定は管理していない。
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

p27 = pd.read_parquet(os.path.join(HERE, "pred_W8_claims_v_core.parquet"))
p27["origin"] = pd.to_datetime(p27["origin"])
p27 = p27.sort_values("origin").reset_index(drop=True)
p27["month"] = p27["origin"].dt.strftime("%Y-%m")
p27["e27"] = p27["y"] - p27["pred"]
assert len(p27) == 78, len(p27)

SHARP = ["2020-03", "2020-04", "2020-05", "2020-07", "2021-04",
         "2021-07", "2021-10", "2022-07", "2022-10"]
p27["sharp"] = p27["month"].isin(SHARP)
assert int(p27["sharp"].sum()) == 9

def surprise(s):
    """s: monthly Series (DatetimeIndex). surprise = x_t - mean(x_{t-12..t-1})."""
    return s - s.shift(1).rolling(12, min_periods=6).mean()

def trailing_std(s, win=60, minp=24):
    return s.shift(1).rolling(win, min_periods=minp).std()

def corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])

def slope_r2(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.std() == 0:
        return None, None
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(b), float(1 - ss_res / ss_tot) if ss_tot > 0 else None

def evaluate(df, sx_col):
    """df has month, e27, sharp, sx_col. Returns metric dict."""
    d = df.dropna(subset=[sx_col]).copy()
    out = {"n": int(len(d))}
    for name, sub in [("all", d), ("sharp", d[d["sharp"]]), ("normal", d[~d["sharp"]])]:
        out[f"corr_{name}"] = corr(sub[sx_col], sub["e27"])
    b, r2 = slope_r2(d[sx_col], d["e27"])
    out["slope_all"] = b
    out["r2_all"] = r2
    sh = d[d["sharp"]]
    agree = int(np.sum(np.sign(sh[sx_col]) == np.sign(sh["e27"])))
    out["sharp_sign_agree"] = agree
    out["sharp_n"] = int(len(sh))
    c_all, c_norm = out["corr_all"], out["corr_normal"]
    out["guide_pass"] = bool(c_all is not None and c_all >= 0.3 and agree >= 6
                             and c_norm is not None and c_norm > 0)
    out["sharp_detail"] = [
        {"month": r["month"], "e": round(float(r["e27"]), 4),
         "sx": round(float(r[sx_col]), 4)}
        for _, r in sh.sort_values("month").iterrows()]
    return out

def align(base, series, name):
    s = series.copy()
    s.index = pd.to_datetime(s.index).strftime("%Y-%m")
    out = base.copy()
    out[name] = out["month"].map(s)
    return out

base = p27[["month", "e27", "sharp"]].copy()
out = {"wave": 60, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                    "core": "EXP2-0027", "core_oos": 0.1497},
       "note": "All diagnostic (stage 3 of revision 6). Proxy values are "
               "pre-deadline only (deadline-vintage PPI lags, release-gated "
               "Manheim, lagged ZORI). Surprise = value - trailing 12m mean "
               "(past only), same definition as wave 59.",
       "reference_wave59_realised_corr": {"air": 0.448, "lodg": 0.330, "shelter": 0.317}}

# ---- EXP2-0182: travel PPI (deadline vintage, lag1) ----
pv = pd.read_parquet(os.path.join(HERE, "ppi_deadline_vint.parquet"))
pv.index = pd.to_datetime(pv.index)
sx_air = surprise(pv["ppi_air__mom_l1"])
sx_hot = surprise(pv["ppi_hot__mom_l1"])
z_air = sx_air / trailing_std(sx_air)
z_hot = sx_hot / trailing_std(sx_hot)
combined = (z_air + z_hot) / 2.0
d = align(base, sx_air, "sx_air")
d = align(d, sx_hot, "sx_hot")
d = align(d, combined, "sx_comb")
out["EXP2-0182"] = {
    "ppi_air_l1": evaluate(d, "sx_air"),
    "ppi_hot_l1": evaluate(d, "sx_hot"),
    "combined_std": evaluate(d, "sx_comb")}

# ---- EXP2-0183: Manheim (release-gated panel) ----
pn = pd.read_parquet(os.path.join(HERE, "panel_p2.parquet"))
pn.index = pd.to_datetime(pn.index)
sx_mh = surprise(pn["mh0__mom_l1"])
sx_gd = surprise(pn["gd_manheim__mom2"])
d = align(base, sx_mh, "sx_mh")
d = align(d, sx_gd, "sx_gd")
out["EXP2-0183"] = {
    "mh0_mom_l1": evaluate(d, "sx_mh"),
    "gd_manheim_mom2": evaluate(d, "sx_gd")}

# ---- EXP2-0184: ZORI (lag1) ----
zf = pd.read_parquet(os.path.join(HERE, "zori_features.parquet"))
zf.index = pd.to_datetime(zf.index)
z_l1 = zf["zori__mom_l1"]
z_avg3 = z_l1.rolling(3, min_periods=3).mean()
sx_z = surprise(z_l1)
sx_z3 = surprise(z_avg3)
d = align(base, sx_z, "sx_z")
d = align(d, sx_z3, "sx_z3")
out["EXP2-0184"] = {
    "zori_mom_l1": evaluate(d, "sx_z"),
    "zori_l1_avg3": evaluate(d, "sx_z3")}

with open(os.path.join(HERE, "results_p2_wave60.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

for exp, arms in [("EXP2-0182", out["EXP2-0182"]), ("EXP2-0183", out["EXP2-0183"]),
                  ("EXP2-0184", out["EXP2-0184"])]:
    for arm, m in arms.items():
        print(f"{exp} {arm}: n={m['n']} corr_all={m['corr_all']} "
              f"corr_sharp={m['corr_sharp']} corr_normal={m['corr_normal']} "
              f"slope={m['slope_all']} R2={m['r2_all']} "
              f"sharp_sign={m['sharp_sign_agree']}/{m['sharp_n']} guide={m['guide_pass']}")
print("WROTE results_p2_wave60.json")
