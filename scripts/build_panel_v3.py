"""パネルv3: ボトムアップ型エンジン用の項目セル・ウエイト・経路特徴量。

設計（2026-11-13、ユーザーが根本入れ替えを承認）:
- CPIを4セルに分割（互いに素で全体を覆う、BLS集計ツリーに沿う）:
  food=CPIUFDSL, energy=CPIENGSL, goods=CUSR0000SACL1E（食料・エネルギー除く財）,
  serv=CUSR0000SASLE（エネルギー除くサービス。住居を含む最大セル）
- ウエイト: 1995-2007年（DEV開始前）の実績で sum-to-1・非負の最小二乗により初期シェアを推定し、
  以後は価格更新の漸化式 w_i(t) ∝ w_i(t-1)*(1+m_i(t-1))/(1+y(t-1)) で月次更新する。
  したがって月tのウエイトは t-1 までの実績だけで決まり、先読みはない。
- セル特徴量: 各セルの前月比の lag1/lag2/avg3/avg6/avg12（暦月ベース、パネルv2と同規約）。
  住居・家賃・帰属家賃・中古車・新車のラグもドライバーとして収録。
- エネルギー経路特徴量（対象月t内の動き。CPI発表前に判明している fast 情報）:
  週次ガソリンの月末値ベース前月比・月内変化、日次Brentの月末値ベース前月比・月内変化。
- panel.parquet（v2）は変更しない。v3は v2 と同じ月次インデックスで追加ファイルとして持つ。
"""
import json, os, subprocess
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")

CELLS = {"food": "CPIUFDSL", "energy": "CPIENGSL", "goods": "CUSR0000SACL1E", "serv": "CUSR0000SASLE"}
EXTRA_LEVELS = {"shelter": "CUSR0000SAH1", "rent": "CUSR0000SEHA", "oer": "CUSR0000SEHC",
                "usedcar": "CUSR0000SETA02", "newcar": "CUSR0000SETA01"}


def load_raw(sid):
    path = os.path.join(RAW, sid + ".csv")
    if not os.path.exists(path):
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        subprocess.run(["curl", "-s", "--max-time", "60", url, "-o", path], check=True)
    df = pd.read_csv(path)
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("date")["value"].sort_index()


def mom(level_monthly):
    return level_monthly.pct_change(1, fill_method=None) * 100


def lag_feats(s, prefix):
    return {
        f"{prefix}__lag1": s.shift(1), f"{prefix}__lag2": s.shift(2),
        f"{prefix}__avg3": s.shift(1).rolling(3, min_periods=2).mean(),
        f"{prefix}__avg6": s.shift(1).rolling(6, min_periods=3).mean(),
        f"{prefix}__avg12": s.shift(1).rolling(12, min_periods=6).mean(),
    }


def main():
    months = pd.date_range("1995-01-01", "2026-10-01", freq="MS")
    y = mom(load_raw("CPIAUCSL").resample("MS").mean()).reindex(months)
    y_core = mom(load_raw("CPILFESL").resample("MS").mean()).reindex(months)
    cm = {}
    for cell, sid in CELLS.items():
        cm[cell] = mom(load_raw(sid).resample("MS").mean()).reindex(months)
    M = pd.DataFrame(cm)

    # --- ウエイト: 1995-2007で初期シェアを推定（sum=1 の重み付きペナルティ行つき lsq_linear）---
    fit_mask = (M.index >= "1996-01-01") & (M.index <= "2007-12-01") & np.isfinite(y) & np.isfinite(M).all(axis=1)
    A = M[fit_mask].values
    b = y[fit_mask].values
    W = 50.0  # sum-to-1 を強く課す
    A_aug = np.vstack([A, W * np.ones((1, A.shape[1]))])
    b_aug = np.concatenate([b, [W]])
    res = lsq_linear(A_aug, b_aug, bounds=(0.0, 1.0))
    s0 = res.x / res.x.sum()
    print("fitted shares (1996-2007):", dict(zip(CELLS, np.round(s0, 4))), "fit n =", int(fit_mask.sum()))

    # --- 価格更新の漸化式で月tのウエイトを作る（t-1までの実績のみ使用）---
    w = pd.DataFrame(index=months, columns=list(CELLS), dtype=float)
    cur = s0.copy()
    cell_names = list(CELLS)
    for t in months:
        w.loc[t] = cur  # 月tの変化に適用するウエイト（t-1時点の価格で評価）
        mt_prev = M.loc[t] if t in M.index else None
        # 次月のウエイトは今月の相対価格変化で更新（今月のセル前月比と総合が揃う月だけ）
        if mt_prev is not None and np.isfinite(mt_prev).all() and np.isfinite(y.loc[t]):
            upd = cur * (1 + mt_prev.values / 100.0) / (1 + y.loc[t] / 100.0)
            cur = upd / upd.sum()
    w.columns = [f"w_{c}" for c in cell_names]

    # --- 再構成の検証（実績セル×ウエイトで総合・コアをどこまで再現できるか）---
    recon = (M * w.values).sum(axis=1)
    recon_core = (M[["goods", "serv"]] * w[["w_goods", "w_serv"]].values).sum(axis=1) / (w["w_goods"] + w["w_serv"])
    stats = {}
    for era, (a, b_) in {"2008-2019": ("2008-01-01", "2019-12-01"), "2020-2026": ("2020-01-01", "2026-10-01")}.items():
        msk = (months >= a) & (months <= b_) & np.isfinite(y) & np.isfinite(recon)
        stats[era] = {
            "headline_rmse": float(np.sqrt(np.mean((recon[msk] - y[msk]) ** 2))),
            "core_rmse": float(np.sqrt(np.mean((recon_core[msk] - y_core[msk]) ** 2))),
            "n": int(msk.sum()),
        }
    print("reconstruction:", json.dumps(stats, indent=1))
    print("shares 2020-01:", {c: round(float(w.loc['2020-01-01', f'w_{c}']), 4) for c in cell_names},
          "| 2026-10:", {c: round(float(w.loc['2026-10-01', f'w_{c}']), 4) for c in cell_names})

    out = pd.DataFrame(index=months)
    for cell in cell_names:
        out[f"cm_{cell}"] = M[cell]
        for k, v in lag_feats(M[cell], f"cm_{cell}").items():
            out[k] = v.reindex(months)
    out = pd.concat([out, w], axis=1)
    # ドライバー用ラグ（住居・家賃・帰属家賃・中古車・新車）
    for name, sid in EXTRA_LEVELS.items():
        ms = mom(load_raw(sid).resample("MS").mean()).reindex(months)
        out[f"drv_{name}__lag1"] = ms.shift(1)
        out[f"drv_{name}__avg3"] = ms.shift(1).rolling(3, min_periods=2).mean()
        out[f"drv_{name}__avg12"] = ms.shift(1).rolling(12, min_periods=6).mean()
    # エネルギー分割サブセル（2026-11-13 監査第6弾・手順4）: 財（ガソリン・燃料油等、CUSR0000SACE。
    # FREDタイトルと原データで確認: 前月比の標準偏差 5.4・cm_energy との相関 0.986）と
    # サービス（電気・都市ガス、CUSR0000SEHF）。cm_energy の内訳として BottomUpSplitEEN が使う。
    for name, sid in {"ecomm": "CUSR0000SACE", "eserv": "CUSR0000SEHF"}.items():
        ms = mom(load_raw(sid).resample("MS").mean()).reindex(months)
        out[f"cm_{name}"] = ms
        for k, v in lag_feats(ms, f"cm_{name}").items():
            out[k] = v.reindex(months)
    # エネルギー経路特徴量（対象月内の情報）
    gas = load_raw("GASREGW")
    gm = gas.resample("MS")
    gas_last, gas_first = gm.last().reindex(months), gm.first().reindex(months)
    out["path_gas_lw_mom"] = (gas_last / gas_last.shift(1) - 1) * 100
    out["path_gas_intra"] = (gas_last / gas_first - 1) * 100
    brent = load_raw("DCOILBRENTEU")
    bm = brent.resample("MS")
    br_last, br_first = bm.last().reindex(months), bm.first().reindex(months)
    out["path_brent_eom_mom"] = (br_last / br_last.shift(1) - 1) * 100
    out["path_brent_intra"] = (br_last / br_first - 1) * 100

    out.to_parquet(os.path.join(BASE, "data", "panel_v3.parquet"))
    summary = {
        "panel_version": 3, "cells": CELLS, "fitted_shares_1996_2007": dict(zip(cell_names, [float(x) for x in s0])),
        "reconstruction": stats,
        "shares_2020_01": {c: float(w.loc["2020-01-01", f"w_{c}"]) for c in cell_names},
        "shares_2026_10": {c: float(w.loc["2026-10-01", f"w_{c}"]) for c in cell_names},
        "n_months": int(len(out)), "columns": list(out.columns),
    }
    with open(os.path.join(BASE, "data", "panel_v3_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("panel_v3 saved:", out.shape)


if __name__ == "__main__":
    main()
