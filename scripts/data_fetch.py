"""FREDからデータを取得し、予測時点ルールを適用したパネルを作る。
- 取得: fredgraph CSV（APIキー不要）。data/raw/<ID>.csv に保存。
- パネル: 行=対象月M、列= y(CPI前月比%) + 特徴量。
  月次指標は参照月 <= M-lag の値から作る（発表済みのものだけ）。
  日次・週次指標は対象月Mの月平均まで使う（CPI発表前に判明している）。
- CPI自体の構成項目は特徴量に入れない。直前値（ラグ）は2026-11-12のユーザー許可で使用可:
  総合・コア両方の前月比の lag1・lag2・直近3/6/12か月平均を group=cpi_lag として追加する
  （対象月の月末時点で前月分まで発表済みのため、予測時点ルールに反しない）。
- 欠測処理（パネルv2、2026-11-12監査対応）: 月次カレンダーを維持し、欠測月の行は削除しない。
  pct_change は fill_method=None を明示（前方補完で架空の変化率を作らない）。ラグは暦月ベース。
- 2026-11-13 外部監査（第6弾）対応の2修正:
  (1) 月次ラグの末尾落ち: slow 系列は「shift してから月次カレンダーへ reindex」すると、
      原系列の最終月から lag か月分の値が shift 先の行が無くて落ちる（例: CSUSHPISA lag2 で
      2026-09・10 が欠測化し、real 系セットの評価月が 76 か月に減っていた）。
      reindex してから shift する順序に修正。
  (2) ICSA（新規失業保険申請、週次）の公表日: 週終了日（土曜）の属する月で月平均を作ると、
      月末時点で未公表の週（例: 2020-03-28 終了週は 4/2 公表）が混入する。
      公表日を「週終了 + 5日」と近似し、公表日の属する月へ割り当ててから月平均を作る
      （祝日・正確な公表履歴・当時ビンテージまでは再現しない近似）。
  あわせて ICSA から派生列（group=claims）を作る: 月次変化率・直近12か月ピークからの
  低下率・直近36か月平均からの乖離。いずれも公表日ベースの月次値からのみ作る。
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
    # 項目別CPI（2026-11-12 第8弾で追加）: 指数の前月比を slow lag1 で使う = 対象月時点で公表済みの前月分まで
    "CPIUFDSL":      ("components", "pct", ("slow", 1)),
    "CPIENGSL":      ("components", "pct", ("slow", 1)),
    "CUSR0000SAH1":  ("components", "pct", ("slow", 1)),
    "CUSR0000SEHA":  ("components", "pct", ("slow", 1)),
    "CUSR0000SEHC":  ("components", "pct", ("slow", 1)),
    "CUSR0000SETA02": ("components", "pct", ("slow", 1)),
    "CUSR0000SETA01": ("components", "pct", ("slow", 1)),
    "CUSR0000SACL1E": ("components", "pct", ("slow", 1)),
    "CUSR0000SAS":   ("components", "pct", ("slow", 1)),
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
        out["mom"] = s.pct_change(1, fill_method=None) * 100
        out["mom3"] = s.pct_change(3, fill_method=None) * 100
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
    y = cpi.pct_change(1, fill_method=None) * 100
    y.name = "y"
    y_core = monthly(raw[TARGET_CORE]).pct_change(1, fill_method=None) * 100
    y_core.name = "y_core"
    months = pd.date_range("1995-01-01", y.last_valid_index(), freq="MS")
    panel = pd.DataFrame(index=months)
    panel["y"] = y.reindex(months)
    panel["y_core"] = y_core.reindex(months)
    feature_groups = {}
    icsa_lvl = None
    for sid, (group, kind, (timing, lag)) in REGISTRY.items():
        src = raw[sid]
        if sid == "ICSA":
            # 公表日近似（週終了 + 5日）の属する月へ割り当ててから月次化する
            src = src.copy()
            src.index = src.index + pd.Timedelta(days=5)
        m = monthly(src)
        tr = transforms(m, kind)
        if sid == "ICSA":
            icsa_lvl = tr["lvl"]
        for tname, series in tr.items():
            col = f"{sid.lower()}__{tname}"
            if timing == "slow":
                # 拡張カレンダー（原系列の全期間 ∪ パネル月）上で shift してから切り出す。
                # shift→reindex の順だと末尾 lag か月分が落ち、reindex→shift だと冒頭の
                # 履歴（1995年より前）を使う窓が壊れるため、両方を避けるこの順序にする。
                ext = series.reindex(series.index.union(months))
                panel[col] = ext.shift(lag).reindex(months)
            else:  # fast: 対象月の月平均まで使用可
                panel[col] = series.reindex(months)
            feature_groups[col] = group
    # ICSA 派生列（group=claims、2026-11-13 監査第6弾の手順3用）: 急増と正常化を区別するための3指標。
    # いずれも公表日ベースの月次水準からのみ作る（fast 扱い: 当月の値は月末時点で全て公表済み）。
    if icsa_lvl is not None:
        lvl = icsa_lvl.reindex(months)
        panel["icsa__chg1"] = lvl.pct_change(1, fill_method=None) * 100
        panel["icsa__peakdrop12"] = (lvl / lvl.rolling(12, min_periods=12).max() - 1) * 100
        panel["icsa__dev36"] = (lvl / lvl.rolling(36, min_periods=12).mean() - 1) * 100
        for c in ("icsa__chg1", "icsa__peakdrop12", "icsa__dev36"):
            feature_groups[c] = "claims"
    # CPI自体の直前値（ラグ）: 2026-11-12 ユーザー許可。前月分まで発表済みの範囲のみ。
    # 欠測処理（2026-11-12 監査対応、パネルv2）: 月次カレンダーを維持したまま作る。
    # lag1/lag2 は暦月の厳密な前月・前々月（欠測月には NaN を置き、直前の有効月で代用しない）。
    # avgN は窓内の利用可能な月での平均とし、窓の半数未満しか無ければ NaN（定義として明示）。
    for prefix, src in (("cpiaucsl", y), ("cpilfesl", y_core)):
        s = src.reindex(src.index.union(months))  # 拡張カレンダー上でラグを作り、後で months で切り出す
        panel[f"{prefix}__lag1"] = s.shift(1).reindex(months)
        panel[f"{prefix}__lag2"] = s.shift(2).reindex(months)
        panel[f"{prefix}__avg3"] = s.shift(1).rolling(3, min_periods=2).mean().reindex(months)
        panel[f"{prefix}__avg6"] = s.shift(1).rolling(6, min_periods=3).mean().reindex(months)
        panel[f"{prefix}__avg12"] = s.shift(1).rolling(12, min_periods=6).mean().reindex(months)
        for tname in ("lag1", "lag2", "avg3", "avg6", "avg12"):
            feature_groups[f"{prefix}__{tname}"] = "cpi_lag"
    # パネルv2: 欠測月（y が無い月）も行を削除せずカレンダーに残す。予測・評価の可否は engine 側が
    # 特徴量と正解の有限性で判定し、理由（前月欠測など）は月単位で追えるようにする。
    panel.to_parquet(os.path.join(BASE, "data", "panel.parquet"))
    import sklearn
    summary = {
        "panel_version": 2,
        "panel_revision": "2026-11-13 fix (audit wave 6): slow-lag tail order (reindex before shift) + ICSA release-date approximation (week-end + 5 days, assigned to release month) + claims derived columns (icsa__chg1/peakdrop12/dev36)",
        "env": {"pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
        "missing_target_months": {
            "y": [str(d.date())[:7] for d in panel.index[panel["y"].isna()]],
            "y_core": [str(d.date())[:7] for d in panel.index[panel["y_core"].isna()]],
        },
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
