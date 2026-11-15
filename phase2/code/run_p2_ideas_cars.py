"""アイディア50 No.21〜30（中古車・新車）の仕分け用診断。
全て診断扱い（候補化しない）。状態定義と計算はこのファイルに事前固定として記録する。
データ: monthly_error_table.csv (e27, in_oos78), panel_p2.parquet (Manheim, リリースゲート済み現在ビンテージ),
pred_W40_used_base_used.parquet / pred_W40_new_base_new.parquet (第40弾の項目モデル。y は初回公表値 cm2_used / cm2_new)。
実行: ~/workspace/sp500-daily/venv/bin/python run_p2_ideas_cars.py
出力: 標準出力に JSON（数値は batch_cars.json へ転記）。
"""
import json
import numpy as np
import pandas as pd

BASE = "."
met = pd.read_csv(f"{BASE}/monthly_error_table.csv")
met["month"] = pd.to_datetime(met["month"])
oos = met[met["in_oos78"]].copy()
SSE = float((oos["e27"] ** 2).sum())
months = oos["month"]

panel = pd.read_parquet(f"{BASE}/panel_p2.parquet")
used = pd.read_parquet(f"{BASE}/pred_W40_used_base_used.parquet")
new = pd.read_parquet(f"{BASE}/pred_W40_new_base_new.parquet")

df = pd.DataFrame(index=months)
df["e27"] = oos.set_index("month")["e27"]
for c in ("mh0__mom", "mh0__mom_l1", "gd_manheim__mom2", "gd_manheim__avg3"):
    df[c] = panel[c].reindex(months).values
df["used_y"] = used["y"].reindex(months).values
df["used_pred"] = used["pred"].reindex(months).values
df["new_y"] = new["y"].reindex(months).values
df["new_pred"] = new["pred"].reindex(months).values
df["surp_used"] = df["used_y"] - df["used_pred"]
df["surp_new"] = df["new_y"] - df["new_pred"]
df = df.dropna(subset=["e27", "used_y", "new_y"])
n = len(df)
out = {"n_oos": n, "sse_e27_total": SSE}

def sse_share(mask):
    return float((df.loc[mask, "e27"] ** 2).sum() / (df["e27"] ** 2).sum())

def corr(a, b, sub=None):
    d = df if sub is None else df[sub]
    d = d[[a, b]].dropna()
    return {"n": int(len(d)), "corr": float(d[a].corr(d[b]))} if len(d) > 3 else {"n": int(len(d)), "corr": None}

# --- D21 (案21): 観測時点の整合。項目サプライズと Manheim ラグ0 / ラグ1 の対応（項目レベルの切り口。
#     第64弾 EXP2-0193 は e27 に対する同種の計算。本診断は項目サプライズに対するもの）
out["D21_item_timing"] = {
    "corr_surp_used_mh0_lag0": corr("surp_used", "mh0__mom"),
    "corr_surp_used_mh0_lag1": corr("surp_used", "mh0__mom_l1"),
    "sign_disagree_months": int((np.sign(df["mh0__mom"]) != np.sign(df["mh0__mom_l1"])).sum()),
    "sign_disagree_sse_share": sse_share(np.sign(df["mh0__mom"]) != np.sign(df["mh0__mom_l1"])),
}

# --- D23 (案23): 転嫁の非対称性（Manheim 側のみ）。mh0__mom_l1 の符号で月を分け、
#     項目サプライズとの対応が下落月と上昇月で違うかを見る（販売店吸収仮説の間接診断）
down = df["mh0__mom_l1"] < 0
up = df["mh0__mom_l1"] >= 0
out["D23_passthrough_asym"] = {
    "down_months": {"n": int(down.sum()), "sse_share": sse_share(down),
                    "corr_surp_used_mh0_l1": corr("surp_used", "mh0__mom_l1", down),
                    "mean_surp_used": float(df.loc[down, "surp_used"].mean())},
    "up_months": {"n": int(up.sum()), "sse_share": sse_share(up),
                  "corr_surp_used_mh0_l1": corr("surp_used", "mh0__mom_l1", up),
                  "mean_surp_used": float(df.loc[up, "surp_used"].mean())},
    "all_corr_surp_used_mh0_l1": corr("surp_used", "mh0__mom_l1"),
}

# --- D25 (案25): モデル年更新窓（9〜10月）への誤差と項目サプライズの集中
win = df.index.month.isin([9, 10])
def item_block(col_y, col_pred, mask):
    d = df[mask]
    s = d[col_y] - d[col_pred]
    return {"n": int(len(d)), "surprise_rmse": float(np.sqrt((s ** 2).mean())),
            "surprise_mean": float(s.mean()), "item_mom_mean": float(d[col_y].mean())}
out["D25_model_year_window"] = {
    "window_months": int(win.sum()), "window_sse_share": sse_share(win),
    "used_in": item_block("used_y", "used_pred", win), "used_out": item_block("used_y", "used_pred", ~win),
    "new_in": item_block("new_y", "new_pred", win), "new_out": item_block("new_y", "new_pred", ~win),
}
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
