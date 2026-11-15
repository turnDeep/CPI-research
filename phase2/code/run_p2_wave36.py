"""フェーズ2 第36弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R4。
  EXP2-0110 W36_r4_bu: 再構築 BU。EXP2-0020 と同一条件で、
    エネルギーセル = energy ラグ5本 + GAS + [gas_sa_sf_vint__mom,
      gas_sa_sf_vint__mom3, gas_sf_avail] (第32弾 0098 と同一)。
    財セル = goods ラグ5本 + MH_LAG + [ppi_cg__re0, ppi_cg__mom_l1,
      ppi_cg__mom_l2] (第29弾 0089 と同一)。
    サービスセル = serv ラグ5本 + [ppi_air__re0, ppi_air__mom_l1,
      ppi_air__mom_l2] (第30弾 0092 と同一) + [zori__mom, zori__mom_l1,
      zori__mom_l2] (第31弾 0095 と同一)。サービスセルのみ MIN_TRAIN=36
    (第31弾と同一)。食料セルは 0020 と同一。
    宿泊・中古車変換・sin/cos 併用・R3 補正類は除外 (事前固定の棚卸し参照)。
  EXP2-0111 W36_r4_bu5050: 0110 の集約予測と EXP2-0027 の直接予測の 50:50。
    あてはめなし。0027 の DEV 分は第24弾と同一方法で DEV2+OOS2 起源に
    再フィットし (w8 選定パラメータ)、OOS 部分が保存済みと 1e-9 以内で
    一致することを確認してから使う。
  EXP2-0112 W36_r4_diag: 診断。(i) 集約予測の MZ 回帰 (対照・0110・0111)。
    (ii) セル単位の MZ 回帰 (再構築 BU)。(iii) 各セルモデルの起源ごとの
    再フィットによる新規特徴量の利用棚卸し (係数非ゼロの OOS 起源割合・
    係数中央値)。(iv) 再構築 BU のセル別 RMSE と対照との比較。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。パラメータは
  0020 の選定値を全腕で共用 (総合 alpha 0.01 / l1_ratio 0.5、コア alpha 0.03 /
  l1_ratio 0.2、財セル alpha×0.3)。
評価は DEV2/OOS、aggregate2 + metrics + add_intervals、paired t vs 0020/S3/0027。
セル自体の OOS RMSE (pred_<cell> vs cm2_<cell>) も腕ごとに併記する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import add_intervals, metrics, SETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, fit_pred, enet, MIN_TRAIN
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga
from run_p2_wave27 import energy_cell_rmse
from run_p2_wave28 import paired, onset_sse_share, goods_cell_rmse
from run_p2_wave29 import build_ppi_ragged
from run_p2_wave30 import build_ppi_air_ragged, serv_cell_rmse
from run_p2_wave31 import fit_pred_min

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
SF_FEATS = ["gas_sa_sf_vint__mom", "gas_sa_sf_vint__mom3", "gas_sf_avail"]
PPI_CG = ["ppi_cg__re0", "ppi_cg__mom_l1", "ppi_cg__mom_l2"]
PPI_AIR = ["ppi_air__re0", "ppi_air__mom_l1", "ppi_air__mom_l2"]
ZORI = ["zori__mom", "zori__mom_l1", "zori__mom_l2"]
NEW_FEATS = {"energy": SF_FEATS, "goods": PPI_CG,
             "serv": PPI_AIR + ZORI, "food": []}


def mz_diag(y, pred):
    """MZ 回帰 y = a + b・pred。ddof は cov と var で揃える (第29弾の修正と同じ)。"""
    j = pd.concat([pd.Series(y).rename("y"), pd.Series(pred).rename("p")], axis=1).dropna()
    if len(j) < 10 or j["p"].std() == 0:
        return {"b": None, "a": None, "corr": None, "sd_ratio": None, "n": int(len(j))}
    b = float(np.cov(j["p"], j["y"], ddof=0)[0, 1] / np.var(j["p"], ddof=0))
    a = float(j["y"].mean() - b * j["p"].mean())
    return {"b": b, "a": a,
            "corr": float(np.corrcoef(j["p"], j["y"])[0, 1]),
            "sd_ratio": float(j["p"].std() / j["y"].std()),
            "n": int(len(j))}


def cell_rmse(F, preds, origins, pcol, ycol):
    j = preds.loc[origins].copy()
    j["y"] = F.loc[j.index, ycol]
    ok = np.isfinite(j[pcol]) & np.isfinite(j["y"])
    d = j[ok]
    if len(d) == 0:
        return {"rmse": None, "n": 0}
    return {"rmse": float(np.sqrt(np.mean((d[pcol] - d["y"]) ** 2))), "n": int(len(d))}


def fit_pred_coef_min(F, feats, target, o, params, min_train):
    """run_p2_wave2.fit_pred と同一のフィットを行い、(予測, 標準化後係数dict) を返す。
    第24弾の fit_pred_coef と同一だが、最小訓練月数を min_train にする。
    特徴量が origin で有限でない等でフィットしない場合は (nan, None)。"""
    d = F[feats + [target]].loc[:o].iloc[:-1].dropna()
    if len(d) < min_train or not np.isfinite(F.loc[o, feats]).all():
        return np.nan, None
    ages = (o - d.index).days / 30.4375
    w = 0.5 ** (ages / 60.0)
    m = enet(params["alpha"], params["l1_ratio"])
    m.fit(d[feats].values, d[target].values, m__sample_weight=w)
    pred = float(m.predict(F.loc[[o], feats].values)[0])
    coefs = {f: float(c) for f, c in zip(feats, m.named_steps["m"].coef_)}
    return pred, coefs


def run_arm_r4(F, params, origins):
    """再構築 BU。予測に加えセルごとの係数も回収する (診断 0112 の棚卸し用)。
    food/energy/goods は MIN_TRAIN=60、serv のみ MIN_TRAIN=36 (第31弾と同一)。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * 0.3
    cell_specs = [("food", [f"food__{l}" for l in LAGS], "cm2_food", params, MIN_TRAIN),
                  ("energy", [f"energy__{l}" for l in LAGS] + GAS + SF_FEATS, "cm2_energy", params, MIN_TRAIN),
                  ("goods", [f"goods__{l}" for l in LAGS] + MH_LAG + PPI_CG, "cm2_goods", gp, MIN_TRAIN),
                  ("serv", [f"serv__{l}" for l in LAGS] + PPI_AIR + ZORI, "cm2_serv", params, 36)]
    rows, coef_rows = [], []
    for o in origins:
        row = {"origin": o}
        for name, feats, tgt, p, mt in cell_specs:
            pred, coefs = fit_pred_coef_min(F, feats, tgt, o, p, mt)
            row[f"pred_{name}"] = pred
            if coefs is not None:
                coef_rows.append({"origin": o, "cell": name, **coefs})
        rows.append(row)
    return pd.DataFrame(rows).set_index("origin"), coef_rows


def refit_direct_0027(FP, feats, tcol, params, origins):
    """第24弾と同一方法で直接モデル (0027) を起源ごとに再フィットする。
    学習は < o の有限行のみ、ew60・毎月再学習、MIN_TRAIN=60。"""
    usable = FP[feats + [tcol]].dropna()
    preds = {}
    for o in origins:
        if o not in usable.index:
            continue
        train = usable[usable.index < o]
        if len(train) < MIN_TRAIN:
            continue
        ages = (o - train.index).days / 30.4375
        w = 0.5 ** (ages / 60.0)
        model = Pipeline([("sc", StandardScaler()),
                          ("m", ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=8000))])
        model.fit(train[feats].values, train[tcol].values, m__sample_weight=w)
        preds[o] = float(model.predict(usable.loc[[o], feats].values)[0])
    return preds


def blend_frame(bu_df, direct_pred, F, ycol):
    """50:50 合成。bu_df は aggregate2 の出力 (origin 列あり)、direct_pred は
    {origin: pred}。共通起源のみで合成する。"""
    b = bu_df.set_index("origin")
    rows = []
    for o, r in b.iterrows():
        if o not in direct_pred or not np.isfinite(r["pred"]):
            continue
        rows.append({"origin": o, "y": float(r["y"]), "pred": float(0.5 * r["pred"] + 0.5 * direct_pred[o]),
                     "y_prev": float(r["y_prev"])})
    return pd.DataFrame(rows)


def main():
    F = load_frame()
    # ---------- 特徴量の構築 (新規取得なし。既存 parquet + ゲート確認済みのもの) ----------
    R = pd.read_parquet(os.path.join(BASE, "r1_gas_vint_features.parquet"))
    for c in SF_FEATS:
        F[c] = R[c]
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    gate = json.load(open(os.path.join(BASE, "r2_audit_gate_report.json")))["gate"]
    feats_cg, _ = build_ppi_ragged(A, gate)
    feats_air, _ = build_ppi_air_ragged(A, gate)
    for c in feats_cg.columns:
        F[c] = feats_cg[c]
    for c in feats_air.columns:
        F[c] = feats_air[c]
    Z = pd.read_parquet(os.path.join(BASE, "zori_features.parquet"))
    j = pd.concat([Z["zori__mom"].rename("z"), A["zori__mom"].rename("a")], axis=1).dropna()
    assert np.allclose(j["z"], j["a"], equal_nan=True), "zori__mom mismatch between sources"
    print(f"zori source check OK: {len(j)} overlapping months", flush=True)
    F["zori__mom"] = Z["zori__mom"]
    F["zori__mom_l1"] = Z["zori__mom_l1"]
    F["zori__mom_l2"] = Z["zori__mom"].shift(2)
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    # 新規特徴量の可用性チェック (DEV+OOS 全起源で有限であること)
    for c in SF_FEATS + PPI_CG + PPI_AIR + ZORI:
        n_dev = int(F.loc[dev_o, c].notna().sum())
        n_oos = int(F.loc[oos_o, c].notna().sum())
        print(f"feature {c}: DEV {n_dev}/{len(dev_o)} OOS {n_oos}/{len(oos_o)}", flush=True)
        assert n_dev == len(dev_o) and n_oos == len(oos_o), f"{c} missing in DEV/OOS"
    for key in ("ppi_coregoods", "ppi_air"):
        n_gate_on = sum(1 for t in dev_o + oos_o
                        if t in {pd.Timestamp(m) for m in gate[key]["available_months"]})
        print(f"gate ON {key} in DEV+OOS: {n_gate_on}/{len(dev_o) + len(oos_o)}", flush=True)

    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]
    w8 = json.load(open(os.path.join(BASE, "results_p2_wave8.json")))["results"]["W8_claims_v"]

    # ---------- 対照: EXP2-0020 の再現 ----------
    control = {}
    for target in TARGETS:
        p = PARAMS_0020[target]
        assert w6[target]["params"] == p, f"params mismatch {target}"
        preds = run_arm_ga(F, p, dev_o + oos_o)
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        pub = w6[target]["oos"]["rmse"]
        print(f"control 0020 {target}: DEV {dm['rmse']:.6f} OOS {om['rmse']:.6f} "
              f"(published {pub:.6f}) n={om['n']} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and om['n'] == 78 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and om["n"] == 78, f"EXP2-0020 {target} reproduction failed"
        control[target] = {"preds": preds, "dev_df": dev_df, "oos_df": oos_df,
                           "dev": dm, "oos": om}

    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}

    # ---------- 0027 直接モデルの再フィット (DEV2+OOS2 起源、50:50 腕の DEV 分用) ----------
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    direct_refit = {}
    for target in TARGETS:
        feats = SETS["S3_mh0"] + CLAIMS_V
        bp = w8[target]["params"]
        preds = refit_direct_0027(FP, feats, YCOL[target], bp, dev_o + oos_o)
        saved = ref_0027[target].set_index("origin")
        common = [o for o in preds if o in saved.index and np.isfinite(saved.loc[o, "pred"])]
        maxdiff = float(np.max([abs(preds[o] - float(saved.loc[o, "pred"])) for o in common])) if common else None
        print(f"direct 0027 refit {target}: fits={len(preds)} OOS repro maxdiff={maxdiff}", flush=True)
        assert maxdiff is not None and maxdiff < 1e-9, f"direct 0027 {target} reproduction failed"
        direct_refit[target] = preds

    # ---------- 実験1: R4 再構築 BU ----------
    results, paired_all = {}, {}
    arm_frames = {}
    r4 = {}
    for target in TARGETS:
        p = PARAMS_0020[target]
        preds, coef_rows = run_arm_r4(F, p, dev_o + oos_o)
        # 健全性チェック: fit_pred_coef_min の予測が fit_pred と一致すること (1起源)
        o0 = dev_o[10]
        chk, _ = fit_pred_coef_min(F, [f"energy__{l}" for l in LAGS] + GAS + SF_FEATS,
                                   "cm2_energy", o0, p, MIN_TRAIN)
        chk2 = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS + SF_FEATS, "cm2_energy", o0, p)
        assert abs(chk - chk2) < 1e-12, "fit_pred_coef_min vs fit_pred mismatch"
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        assert om["n"] == 78, f"W36_r4_bu {target} OOS n={om['n']}, expected 78"
        om["onset_sse_share"] = onset_sse_share(oos_df)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        cells = {c: {"dev": cell_rmse(F, preds, dev_o, f"pred_{c}", f"cm2_{c}"),
                     "oos": cell_rmse(F, preds, oos_o, f"pred_{c}", f"cm2_{c}")}
                 for c in ("food", "energy", "goods", "serv")}
        results["W36_r4_bu"] = results.get("W36_r4_bu", {})
        results["W36_r4_bu"][target] = {
            "params": dict(p, goods_alpha_scale=0.3, serv_min_train=36, min_train=60,
                           energy_features=GAS + SF_FEATS,
                           goods_features=MH_LAG + PPI_CG,
                           serv_features=PPI_AIR + ZORI),
            "dev": dm, "oos": om, "candidate": cand,
            "cell_dev_rmse": {c: cells[c]["dev"] for c in cells},
            "cell_oos_rmse": {c: cells[c]["oos"] for c in cells}}
        print(f"W36_r4_bu {target}: DEV n {dm['n']} DEV {dm['rmse']:.4f} "
              f"OOS n {om['n']} OOS {om['rmse']:.4f} (naive {om['naive_rmse']:.4f}) "
              f"onset {om.get('onset_rmse', float('nan')):.4f} candidate {cand}", flush=True)
        for c in ("food", "energy", "goods", "serv"):
            print(f"  cell {c}: DEV {cells[c]['dev']['rmse']} (n={cells[c]['dev']['n']}) "
                  f"OOS {cells[c]['oos']['rmse']} (n={cells[c]['oos']['n']})", flush=True)
        oos_df.to_parquet(os.path.join(BASE, f"pred_W36_r4_bu_{target}.parquet"))
        arm_frames[("W36_r4_bu", target)] = (preds, dev_df, oos_df)
        r4[target] = {"preds": preds, "dev_df": dev_df, "oos_df": oos_df, "coef_rows": coef_rows}
        paired_all.update(paired(oos_df, ref_0020[target], f"W36_r4_bu_vs_0020_{target}"))
        paired_all.update(paired(oos_df, ref_s3[target], f"W36_r4_bu_vs_S3_{target}"))
        paired_all.update(paired(oos_df, ref_0027[target], f"W36_r4_bu_vs_0027_{target}"))

    # 対照のセル別 RMSE (比較用)
    control_cells = {}
    for target in TARGETS:
        control_cells[target] = {c: {"dev": cell_rmse(F, control[target]["preds"], dev_o, f"pred_{c}", f"cm2_{c}"),
                                     "oos": cell_rmse(F, control[target]["preds"], oos_o, f"pred_{c}", f"cm2_{c}")}
                                 for c in ("food", "energy", "goods", "serv")}

    # ---------- 実験2: R4 BU と直接最良 (0027) の 50:50 ----------
    results["W36_r4_bu5050"] = {}
    blend_frames = {}
    for target in TARGETS:
        dev_b = blend_frame(r4[target]["dev_df"], direct_refit[target], F, YCOL[target])
        oos_b = add_intervals(blend_frame(r4[target]["oos_df"], direct_refit[target], F, YCOL[target]))
        dm, om = metrics(dev_b), metrics(oos_b)
        assert om["n"] == 78, f"W36_r4_bu5050 {target} OOS n={om['n']}, expected 78"
        om["onset_sse_share"] = onset_sse_share(oos_b)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        results["W36_r4_bu5050"][target] = {
            "params": {"blend": "0.5 * W36_r4_bu + 0.5 * EXP2-0027 direct",
                       "direct_params": w8[target]["params"]},
            "dev": dm, "oos": om, "candidate": cand}
        print(f"W36_r4_bu5050 {target}: DEV n {dm['n']} DEV {dm['rmse']:.4f} "
              f"OOS n {om['n']} OOS {om['rmse']:.4f} (naive {om['naive_rmse']:.4f}) "
              f"onset {om.get('onset_rmse', float('nan')):.4f} candidate {cand}", flush=True)
        oos_b.to_parquet(os.path.join(BASE, f"pred_W36_r4_bu5050_{target}.parquet"))
        blend_frames[target] = (dev_b, oos_b)
        paired_all.update(paired(oos_b, ref_0020[target], f"W36_r4_bu5050_vs_0020_{target}"))
        paired_all.update(paired(oos_b, ref_s3[target], f"W36_r4_bu5050_vs_S3_{target}"))
        paired_all.update(paired(oos_b, ref_0027[target], f"W36_r4_bu5050_vs_0027_{target}"))
        paired_all.update(paired(oos_b, r4[target]["oos_df"], f"W36_r4_bu5050_vs_r4bu_{target}"))

    # ---------- 診断 EXP2-0112: MZ 回帰と特徴量の利用棚卸し ----------
    mz = {}
    sources = {"control_0020": control}
    for cname in ("W36_r4_bu",):
        sources[cname] = {t: {"dev_df": arm_frames[(cname, t)][1],
                              "oos_df": arm_frames[(cname, t)][2],
                              "preds": arm_frames[(cname, t)][0]} for t in TARGETS}
    sources["W36_r4_bu5050"] = {t: {"dev_df": blend_frames[t][0],
                                    "oos_df": blend_frames[t][1]} for t in TARGETS}
    for name, src in sources.items():
        mz[name] = {}
        for target in TARGETS:
            for seg in ("dev", "oos"):
                df = src[target][f"{seg}_df"]
                mz[name][f"{target}_{seg}"] = mz_diag(df["y"], df["pred"])
            if "preds" in src[target]:
                preds = src[target]["preds"]
                for c in ("food", "energy", "goods", "serv"):
                    j = preds.copy()
                    j["y_cell"] = F.loc[j.index, f"cm2_{c}"]
                    mz[name][f"{target}_{c}_cell_oos"] = mz_diag(
                        j.loc[oos_o, "y_cell"], j.loc[oos_o, f"pred_{c}"])
                    mz[name][f"{target}_{c}_cell_dev"] = mz_diag(
                        j.loc[dev_o, "y_cell"], j.loc[dev_o, f"pred_{c}"])
        print(f"MZ {name}: headline OOS b={mz[name]['headline_oos']['b']:.3f} "
              f"corr={mz[name]['headline_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['headline_oos']['sd_ratio']:.3f} | "
              f"core OOS b={mz[name]['core_oos']['b']:.3f} "
              f"corr={mz[name]['core_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['core_oos']['sd_ratio']:.3f}", flush=True)

    # 特徴量の利用棚卸し (OOS 起源の係数)
    inventory = {}
    for target in TARGETS:
        coef_rows = r4[target]["coef_rows"]
        inv = {}
        for cell in ("food", "energy", "goods", "serv"):
            rows_oos = [r for r in coef_rows if r["cell"] == cell
                        and OOS2[0] <= r["origin"] <= OOS2[1]]
            cell_inv = {}
            all_feats = set()
            for r in rows_oos:
                all_feats.update(k for k in r if k not in ("origin", "cell"))
            for f in sorted(all_feats):
                vals = np.array([r[f] for r in rows_oos if f in r], dtype=float)
                cell_inv[f] = {"n_fits": int(len(vals)),
                               "frac_zero": float(np.mean(np.abs(vals) < 1e-10)) if len(vals) else None,
                               "median_abs": float(np.median(np.abs(vals))) if len(vals) else None,
                               "frac_nonzero": float(np.mean(np.abs(vals) >= 1e-10)) if len(vals) else None}
            inv[cell] = cell_inv
        inventory[target] = inv
    for target in TARGETS:
        for cell in ("energy", "goods", "serv"):
            newf = {f: inventory[target][cell][f] for f in NEW_FEATS[cell]}
            print(f"inventory {target} {cell} new feats:",
                  {f: (round(v["frac_nonzero"], 2), round(v["median_abs"], 4)) for f, v in newf.items()},
                  flush=True)

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_mz": mz,
               "feature_inventory": inventory,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "cell_dev_rmse": {c: control_cells[t][c]["dev"] for c in control_cells[t]},
                       "cell_oos_rmse": {c: control_cells[t][c]["oos"] for c in control_cells[t]}}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave36.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave36.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
