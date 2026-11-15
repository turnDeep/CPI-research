# -*- coding: utf-8 -*-
"""
ideas50 バッチ「コア財・その他サービス」(No.41-50) の診断計算。
全て診断扱い。事前固定した計算だけを行う:
  D1. 0027 残差 e27 の OOS78 二乗誤差合計と、BU セル (goods/serv) からの寄与誤差の分解。
      ウェイトは y_core_first を bu_actual_goods/bu_actual_serv に回帰して推定する (切片あり)。
      被覆の定義 (改訂15の (a) に対応するセル水準の上限):
        cov_dominant(cell) = そのセルの寄与誤差が e27 と同符号かつ他セル以上の月に座る
                             e27^2 の合計 / 全 e27^2
        corr(e27, c_cell), |c_cell| の二乗和と e27 二乗和の比も併記する。
  D2. No.46 用: BLS 無線電話の測定方法変更 (2025年7月指数〜、一次資料で確認) を境に、
      サービスセル誤差と e27 の大きさが変わったか (制度変更日で事前に区切る診断)。
出力: ideas50/batch_goods_diag.json (数値のみ)。判定文は batch_goods.json に分離する。
"""
import json
import numpy as np
import pandas as pd

BASE = "/home/hatch/workspace/cpi-prediction-bot/phase2"
met = pd.read_csv(f"{BASE}/monthly_error_table.csv")
met["month"] = pd.to_datetime(met["month"])
oos = met[met["in_oos78"]].copy().reset_index(drop=True)
assert len(oos) == 78, len(oos)

y = oos["y_core_first"].to_numpy()
e27 = oos["e27"].to_numpy()
sse27 = float(np.sum(e27 ** 2))
rmse27 = float(np.sqrt(np.mean(e27 ** 2)))

# --- D1: implied cell weights from actuals ---
X = np.column_stack([np.ones(len(oos)), oos["bu_actual_goods"], oos["bu_actual_serv"]])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
w0, wg, ws = [float(b) for b in beta]
fit = X @ beta
r2_weights = float(1 - np.sum((y - fit) ** 2) / np.sum((y - y.mean()) ** 2))

eg = (oos["bu_actual_goods"] - oos["bu_pred_goods"]).to_numpy()   # goods cell MoM error
es = (oos["bu_actual_serv"] - oos["bu_pred_serv"]).to_numpy()     # services cell MoM error
cg = wg * eg   # contribution error, goods
cs = ws * es   # contribution error, services

def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])

def cov_dominant(c_self, c_other):
    m = (np.sign(c_self) == np.sign(e27)) & (np.abs(c_self) >= np.abs(c_other))
    return float(np.sum(e27[m] ** 2) / sse27), [oos.loc[i, "month"].strftime("%Y-%m") for i in np.where(m)[0]]

cov_g, months_g = cov_dominant(cg, cs)
cov_s, months_s = cov_dominant(cs, cg)

# regression of e27 on both contribution errors (attribution, diagnostic)
X2 = np.column_stack([np.ones(len(oos)), cg, cs])
b2, *_ = np.linalg.lstsq(X2, e27, rcond=None)
fit2 = X2 @ b2
r2_e27 = float(1 - np.sum((e27 - fit2) ** 2) / np.sum((e27 - e27.mean()) ** 2))

# top goods-dominant / services-dominant miss months by e27^2
def top_months(mask, k=5):
    idx = np.where(mask)[0]
    order = idx[np.argsort(-e27[idx] ** 2)][:k]
    return [{"month": oos.loc[i, "month"].strftime("%Y-%m"), "e27": round(float(e27[i]), 3),
             "e27_sq_share": round(float(e27[i] ** 2 / sse27), 3)} for i in order]

mg = (np.sign(cg) == np.sign(e27)) & (np.abs(cg) >= np.abs(cs))
ms = (np.sign(cs) == np.sign(e27)) & (np.abs(cs) >= np.abs(cg))

# --- D2: telecom methodology regime split at 2025-07 (BLS-documented) ---
oos["period"] = np.where(oos["month"] >= "2025-07-01", "post", "pre")
d2 = {}
for per, g in oos.groupby("period"):
    idx = g.index.to_numpy()
    d2[per] = {
        "n": int(len(g)),
        "mean_abs_es_serv_cell": float(np.mean(np.abs(es[idx]))),
        "mean_abs_e27": float(np.mean(np.abs(e27[idx]))),
        "rmse_e27": float(np.sqrt(np.mean(e27[idx] ** 2))),
        "sse_share": float(np.sum(e27[idx] ** 2) / sse27),
    }

out = {
    "n_oos": 78,
    "sse27_total": sse27,
    "rmse27": rmse27,
    "implied_weights": {"intercept": w0, "goods": wg, "services": ws, "r2": r2_weights},
    "cell_error_stats": {
        "goods": {"rmse_cell_mom": float(np.sqrt(np.mean(eg ** 2))),
                  "corr_e27_contrib": corr(e27, cg),
                  "contrib_sq_over_sse27": float(np.sum(cg ** 2) / sse27),
                  "cov_dominant": cov_g, "n_dominant_months": int(mg.sum()),
                  "top_dominant_months": top_months(mg)},
        "services": {"rmse_cell_mom": float(np.sqrt(np.mean(es ** 2))),
                     "corr_e27_contrib": corr(e27, cs),
                     "contrib_sq_over_sse27": float(np.sum(cs ** 2) / sse27),
                     "cov_dominant": cov_s, "n_dominant_months": int(ms.sum()),
                     "top_dominant_months": top_months(ms)},
    },
    "e27_on_cell_contrib_regression": {"coef_goods": float(b2[1]), "coef_services": float(b2[2]), "r2": r2_e27},
    "telecom_regime_split_2025_07": d2,
}
with open(f"{BASE}/ideas50/batch_goods_diag.json", "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
