"""フェーズ2 第77弾 (PHASE2.md の事前固定どおり、診断)。
EXP2-0226: e_H = a + w・e_C の恒等式による ΔMSE の2項分解 (DEV・OOS)。
EXP2-0227: 月別改善量の集中度と両コア大外し月。保存予測のみ、新規学習なし。
"""
import json, os
import numpy as np
import pandas as pd
from run_p2_wave76 import build

BASE = os.path.dirname(os.path.abspath(__file__))

def enrich(df):
    df = df.copy()
    df["e_h_bu"] = df["y"] - df["pred_0020"]
    df["e_h_strict"] = df["y"] - df["pred_strict"]
    df["e_bu"] = df["y_core"] - df["implied_core"]
    df["e_27"] = df["y_core"] - df["pred_0027_core"]
    df["w"] = df["core_share"]
    df["a"] = df["e_h_bu"] - df["w"] * df["e_bu"]
    # 恒等式の確認
    assert float((df["e_h_strict"] - (df["a"] + df["w"] * df["e_27"])).abs().max()) < 1e-12
    e_oracle = df["y"] - df["pred_oracle"]
    assert float((e_oracle - df["a"]).abs().max()) < 1e-12
    df["dsq"] = df["e_h_bu"] ** 2 - df["e_h_strict"] ** 2  # 正 = 改善
    return df

def decomp(df):
    a, w = df["a"], df["w"]
    out = {"n": int(len(df)), "E_a2": float(np.mean(a ** 2))}
    for name, ec in (("bu", df["e_bu"]), ("strict", df["e_27"])):
        out[f"mse_{name}"] = float(np.mean((a + w * ec) ** 2))
        out[f"term_w2ec2_{name}"] = float(np.mean(w ** 2 * ec ** 2))
        out[f"term_cross_{name}"] = float(2 * np.mean(a * w * ec))
        s = out["E_a2"] + out[f"term_w2ec2_{name}"] + out[f"term_cross_{name}"]
        assert abs(s - out[f"mse_{name}"]) < 1e-12
    t1 = float(np.mean(w ** 2 * (df["e_27"] ** 2 - df["e_bu"] ** 2)))
    t2 = float(2 * np.mean(a * w * (df["e_27"] - df["e_bu"])))
    dmse = out["mse_strict"] - out["mse_bu"]
    assert abs(t1 + t2 - dmse) < 1e-12, (t1, t2, dmse)
    out.update({"dmse_strict_minus_bu": dmse, "term1_core_accuracy": t1,
                "term2_cancellation_change": t2,
                "rmse_bu": float(np.sqrt(out["mse_bu"])), "rmse_strict": float(np.sqrt(out["mse_strict"]))})
    return out

def monthly(df):
    d = df.sort_values("dsq", ascending=False)
    total = float(df["dsq"].sum())
    top = {f"top{k}_share_of_total": (float(d["dsq"].head(k).sum() / total) if total != 0 else None) for k in (3, 5)}
    both = df[(df["e_bu"].abs() >= 0.2) & (df["e_27"].abs() >= 0.2)]
    minabs = (df.assign(m=df[["e_bu", "e_27"]].abs().min(axis=1)).sort_values("m", ascending=False).head(8))
    fmt = lambda s: [{"month": str(i.date()), "e_bu": float(r["e_bu"]), "e_27": float(r["e_27"]),
                      "same_sign": bool(np.sign(r["e_bu"]) == np.sign(r["e_27"])),
                      "dsq": float(r["dsq"])} for i, r in s.iterrows()]
    return {"total_dsq_sum": total, **top,
            "best5": fmt(d.head(5)), "worst5": fmt(d.tail(5)),
            "both_big_n": int(len(both)), "both_big": fmt(both),
            "both_big_same_sign_n": int(sum(np.sign(both["e_bu"]) == np.sign(both["e_27"]))) if len(both) else 0,
            "top8_min_abs": fmt(minabs)}

def main():
    p27o = pd.read_parquet(os.path.join(BASE, "pred_W8_claims_v_core.parquet"))
    p27o["origin"] = pd.to_datetime(p27o["origin"]); p27o = p27o.set_index("origin")
    oos = enrich(build(p27o.index, p27o))
    p27d = pd.read_parquet(os.path.join(BASE, "pred_W8_claims_v_core_dev.parquet"))
    p27d["origin"] = pd.to_datetime(p27d["origin"]); p27d = p27d.set_index("origin")
    dev_idx = [o for o in p27d.index if pd.Timestamp("2016-01-01") <= o <= pd.Timestamp("2019-12-01")]
    dev = enrich(build(pd.DatetimeIndex(dev_idx), p27d.loc[dev_idx]))

    out = {"oos": {**decomp(oos), **monthly(oos)},
           "dev": {**decomp(dev), **monthly(dev)}}
    cols = ["y", "y_core", "w", "a", "e_bu", "e_27", "e_h_bu", "e_h_strict", "dsq"]
    tab = pd.concat([oos[cols].assign(split="oos"), dev[cols].assign(split="dev")])
    tab.index.name = "origin"
    tab.to_parquet(os.path.join(BASE, "wave77_decomp_monthly.parquet"))
    with open(os.path.join(BASE, "results_p2_wave77.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
