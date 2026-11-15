"""50案 航空・宿泊バッチ (No.11-20) の仕分けと診断計算。
全て診断扱い。PHASE2.md / exp2_registry.json は編集しない。
事前固定した診断:
  - 対象は OOS78 (monthly_error_table.csv の in_oos78)。
  - 項目サプライズ = fr_item - w43_item_base_pred (第43弾の項目モデル基準)。
  - 被覆プロキシ = 符号一致月 (sign(項目サプライズ)==sign(e27)) の e27 二乗誤差シェア、
    および |サプライズ| が中央値以上かつ符号一致の月のシェア。
  - TSA サプライズは第63弾と同一定義 (当月値 - 直前12か月平均)、ラグ1 で e27・航空サプライズと相関。
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "ideas50")


def main():
    met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
    met["month"] = pd.to_datetime(met["month"])
    oos = met[met["in_oos78"]].copy()
    total_sse = float((oos["e27"] ** 2).sum())
    stats = {"n_oos": int(len(oos)), "total_sse_e27": total_sse,
             "rmse_0027": float(np.sqrt(np.mean(oos["e27"] ** 2)))}

    for item, fr, wp in (("air", "fr_air", "w43_air_base_pred"),
                         ("lodg", "fr_lodg", "w43_lodg_base_pred")):
        d = oos.dropna(subset=[fr, wp, "e27"]).copy()
        d["surp"] = d[fr] - d[wp]
        aligned = np.sign(d["surp"]) == np.sign(d["e27"])
        med = d["surp"].abs().median()
        big_aligned = aligned & (d["surp"].abs() >= med)
        stats[item] = {
            "n": int(len(d)),
            "corr_surprise_e27": float(d["surp"].corr(d["e27"])),
            "corr_firstrel_e27": float(d[fr].corr(d["e27"])),
            "sse_share_sign_aligned": float((d.loc[aligned, "e27"] ** 2).sum() / total_sse),
            "n_sign_aligned": int(aligned.sum()),
            "sse_share_big_aligned": float((d.loc[big_aligned, "e27"] ** 2).sum() / total_sse),
            "n_big_aligned": int(big_aligned.sum()),
            "median_abs_surprise": float(med),
        }

    # PPI ゲート15か月 (第68・69弾の被覆、参照値の再計算)
    asof = pd.read_parquet(os.path.join(BASE, "ppi_current_asof.parquet"))
    gate_months = asof.index[asof["air_gate_on"]].strftime("%Y-%m")
    g = oos[oos["month"].dt.strftime("%Y-%m").isin(gate_months)]
    stats["ppi_gate15"] = {"n": int(len(g)),
                           "sse_share": float((g["e27"] ** 2).sum() / total_sse)}

    # TSA (第63弾と同一定義): サプライズ = 当月 - 直前12か月平均、ラグ1で照合
    tsa = pd.read_parquet(os.path.join(BASE, "tsa_monthly.parquet"))["tsa_avg"]
    tsa.index = pd.to_datetime(tsa.index)
    surp = tsa - tsa.shift(1).rolling(12).mean()
    oos = oos.set_index("month")
    oos["tsa_surp_l1"] = surp.shift(1).reindex(oos.index)
    oos["air_surp"] = oos["fr_air"] - oos["w43_air_base_pred"]
    dt = oos.dropna(subset=["tsa_surp_l1", "e27"])
    stats["tsa"] = {"n": int(len(dt)),
                    "corr_surp_l1_e27": float(dt["tsa_surp_l1"].corr(dt["e27"])),
                    "corr_surp_l1_air_surprise": float(dt["tsa_surp_l1"].corr(dt["air_surp"]))}
    with open(os.path.join(OUT, "batch_travel_stats.json"), "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
