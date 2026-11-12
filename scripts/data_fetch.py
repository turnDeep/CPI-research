"""FREDからデータを取得し、予測時点ルールを適用したパネルを作る。
- 取得: fredgraph CSV（APIキー不要）。data/raw/<ID>.csv に保存。
- パネル: 行=対象月M、列= y(CPI前月比%) + 特徴量。
  月次指標は参照月 <= M-lag の値から作る（発表済みのものだけ）。
  日次・週次指標は対象月Mの月平均まで使う（CPI発表前に判明している）。
- CPI自体（ラグ・構成項目）は特徴量に入れない。
"""
import json, os, subprocess, sys
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
os.makedirs(RAW, exist_ok=True)

# sid: (group, kind, timing)  kind: pct/diff/flow/flow2  timing: ("slow", lag) or ("fast", None)
REGISTRY = {
    "PPIACO":        ("ppi", "pct", ("slow", 1)),
    "WPSFD49207":    ("ppi", "pct", ("slow", 1)),
    "PCEPI":         ("alt_prices", "pct", ("slow", 1)),
    "PWHEAMTUSDM":   ("food", "pct", ("slow", 1)),
    "PMAIZMTUSDM":   ("food", "pct", ("slow", 1)),
    "PSOYBUSDM":     ("food", "pct", ("slow", 1)),
    "UNRATE":        ("labor", "diff", ("slow", 1)),
    "PAYEMS":        ("labor", "flow", ("slow", 1)),
    "CES0500000003": ("labor", "pct", ("slow", 1)),
    "INDPRO":        ("demand", "pct", ("slow", 1)),
    "RSXFS":         ("demand", "pct", ("slow", 1)),
    "HOUST":         ("demand", "pct", ("slow", 1)),
    "PERMIT":        ("demand", "pct", ("slow", 1)),
    "M2SL":          ("money", "pct", ("slow", 1)),
    "FEDFUNDS":      ("money", "diff", ("slow", 1)),
    "CSUSHPISA":     ("housing", "pct", ("slow", 2)),
    "MICH":          ("expectations", "diff", ("slow", 1)),
    "DCOILWTICO":    ("energy", "pct", ("fast", None)),
    "DCOILBRENTEU":  ("energy", "pct", ("fast", None)),
    "DHHNGSP":       ("energy", "pct", ("fast", None)),
    "GASREGW":       ("energy", "pct", ("fast", None)),
    "T10YIE":        ("expectations", "diff", ("fast", None)),
    "T5YIE":         ("expectations", "diff", ("fast", None)),
    "DFF":           ("money", "diff", ("fast", None)),
    "DTWEXBGS":      ("money", "pct", ("fast", None)),
    "DEXUSEU":       ("money", "pct", ("fast", None)),
    "ICSA":          ("labor", "flow2", ("fast", None)),
    "NFCI":          ("money", "diff", ("fast", None)),
}
TARGET = "CPIAUCSL"
TARGET_CORE = "CPILFESL"  # 食料・エネルギーを除くコアCPI


def fetch(sid):
    path = os.path.join(RAW, sid + ".csv")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    subprocess.run(["curl", "-s", "--max-time", "60", url, "-o", path], check=True)
    df = pd.read_csv(path)
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.set_index("date")["value"].sort_index()


def monthly(s):
    """月次化: その月の代表値（月次系列は月初日付の値、週次・日次は月平均）。"""
    return s.resample("MS").mean()


def transforms(monthly_series, kind):
    """月次化された系列から変換特徴量を作る（行=参照月）。"""
    s = monthly_series
    out = {}
    if kind == "pct":
        out["mom"] = s.pct_change(1) * 100
        out["mom3"] = s.pct_change(3) * 100
    elif kind == "diff":
        out["diff"] = s.diff(1)
        out["lvl"] = s
    elif kind == "flow":
        out["lvl"] = s
        out["avg3"] = s.rolling(3).mean()
    elif kind == "flow2":
        out["lvl"] = s
        out["diff"] = s.diff(1)
    return out


def main():
    all_ids = [TARGET, TARGET_CORE] + list(REGISTRY.keys())
    raw = {}
    for sid in all_ids:
        raw[sid] = fetch(sid)
        print(f"fetched {sid}: {raw[sid].first_valid_index().date()} .. {raw[sid].last_valid_index().date()} n={raw[sid].notna().sum()}")
    cpi = monthly(raw[TARGET])
    y = cpi.pct_change(1) * 100
    y.name = "y"
    y_core = monthly(raw[TARGET_CORE]).pct_change(1) * 100
    y_core.name = "y_core"
    months = pd.date_range("1995-01-01", y.last_valid_index(), freq="MS")
    panel = pd.DataFrame(index=months)
    panel["y"] = y.reindex(months)
    panel["y_core"] = y_core.reindex(months)
    feature_groups = {}
    for sid, (group, kind, (timing, lag)) in REGISTRY.items():
        m = monthly(raw[sid])
        tr = transforms(m, kind)
        for tname, series in tr.items():
            col = f"{sid.lower()}__{tname}"
            if timing == "slow":
                panel[col] = series.shift(lag).reindex(months)
            else:  # fast: 対象月の月平均まで使用可
                panel[col] = series.reindex(months)
            feature_groups[col] = group
    panel = panel.dropna(subset=["y", "y_core"])
    panel.to_parquet(os.path.join(BASE, "data", "panel.parquet"))
    summary = {
        "target_months": [str(panel.index.min().date()), str(panel.index.max().date())],
        "n_months": int(len(panel)),
        "n_features": int(panel.shape[1] - 2),
        "feature_groups": feature_groups,
        "feature_first_valid": {c: (str(panel[c].first_valid_index().date()) if panel[c].notna().any() else None) for c in panel.columns if c not in ("y", "y_core")},
    }
    with open(os.path.join(BASE, "data", "panel_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("target_months", "n_months", "n_features")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
