"""
component_bridge.py
初回公表値を対象とする項目別モデル。
入力:
    data/panel_auto.csv
    data/cells_first_release.csv
比較:
    baseline: 各項目のCPIラグ + 季節項
    bridge:   baseline + 項目別の代理価格・分散ラグ
外部指標の各行は、origin_date 時点で利用可能だった
値だけで構築されていることが前提。
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
# 元系列の参照月から何か月遅らせるか。
# PPI_lag1等は既にラグ付きなので、追加ラグは0。
PROXIES = {
    "food": {
        "WPSFD49207_lag1": [0],
        "WPSFD49207_lag3": [0],
    },
    "energy": {
        "gas_mom": [0, 1, 2],
        "brent_mom": [0, 1, 2],
    },
    "goods": {
        "mh_mom": [0, 1, 2, 3],
        "WPSFD4131_lag1": [0],
    },
    # 家賃・航空・宿泊等の監査済み入力を追加する場所。
    "serv": {},
}
TARGETS = {
    "headline": list(PROXIES),
    "core": ["goods", "serv"],
}
# 評価結果を見て変更・最適化していない固定設定。
MIN_TRAIN = 60
HALF_LIFE = 60.0
ALPHA = 10.0
def load_data(directory):
    panel = pd.read_csv(
        directory / "panel_auto.csv",
        index_col=0,
        parse_dates=True,
    )
    cells = pd.read_csv(
        directory / "cells_first_release.csv",
        index_col=0,
        parse_dates=True,
    )
    for frame in (panel, cells):
        if (
            frame.index.has_duplicates
            or not (frame.index.day == 1).all()
        ):
            raise ValueError("月初日・重複なしのindexが必要です")
    # 欠測月を詰めず、暦月単位でラグを作る。
    index = pd.date_range(
        panel.index.min(),
        panel.index.max(),
        freq="MS",
    )
    panel = panel.reindex(index)
    cells = cells.reindex(index)
    required = {"origin_date", "release_date", *TARGETS}
    required |= {
        source
        for sources in PROXIES.values()
        for source in sources
    }
    if required - set(panel) or set(PROXIES) - set(cells):
        raise ValueError("必要な入力列が不足しています")
    for col in ("origin_date", "release_date"):
        panel[col] = pd.to_datetime(panel[col])
    known = panel[["origin_date", "release_date"]].dropna()
    if not (known.origin_date < known.release_date).all():
        raise ValueError("予測締切は当月CPIの公表日より前にしてください")
    if (
        np.isinf(panel.select_dtypes("number").to_numpy()).any()
        or np.isinf(cells.to_numpy()).any()
    ):
        raise ValueError("入力に無限大が含まれています")
    return panel, cells
def features(panel, cells, cell, mode):
    origin = panel.origin_date
    released = panel.release_date
    # 各予測時点までに公表済みの過去CPIだけを使用。
    past = pd.DataFrame({
        k: cells[cell].shift(k).where(
            released.shift(k) <= origin
        )
        for k in range(1, 13)
    })
    x = pd.DataFrame({
        "lag1": past[1],
        "lag2": past[2],
    })
    for n, minimum in [(3, 2), (6, 3), (12, 6)]:
        window = past.loc[:, 1:n]
        x[f"avg{n}"] = window.mean(axis=1).where(
            window.count(axis=1) >= minimum
        )
    mandatory = list(x)
    angle = 2 * np.pi * panel.index.month / 12
    x["sin_month"] = np.sin(angle)
    x["cos_month"] = np.cos(angle)
    if mode == "bridge":
        for source, lags in PROXIES[cell].items():
            for lag in lags:
                name = f"{source}_L{lag}"
                # 過去行は、その行の締切時点のスナップショット。
                # 現在の締切より後のスナップショットは使わない。
                x[name] = panel[source].shift(lag).where(
                    origin.shift(lag) <= origin
                )
                x[name + "_available"] = (
                    x[name].notna().astype(float)
                )
        if cell == "energy":
            # 非季調のガソリン変化と季調済みCPIの関係の季節差。
            x["gas_sin"] = x["gas_mom_L0"] * np.sin(angle)
            x["gas_cos"] = x["gas_mom_L0"] * np.cos(angle)
    return x, mandatory
def fit_one(x, y, month, known, mandatory):
    if x.loc[month, mandatory].isna().any():
        return None
    usable = (
        known
        & y.notna()
        & x[mandatory].notna().all(axis=1)
    )
    dates = x.index[usable]
    if len(dates) < MIN_TRAIN:
        return None
    train = x.loc[dates].copy()
    test = x.loc[[month]].copy()
    # 補完値は学習行だけから計算。
    fill = train.mean().fillna(0.0)
    train = train.fillna(fill)
    test = test.fillna(fill)
    age = (month - dates).days.to_numpy() / 30.4375
    weight = 0.5 ** (age / HALF_LIFE)
    # 学習行だけを使った加重標準化。
    a = train.to_numpy()
    a0 = test.to_numpy()
    center = np.average(a, axis=0, weights=weight)
    variance = np.average(
        (a - center) ** 2,
        axis=0,
        weights=weight,
    )
    scale = np.sqrt(np.maximum(variance, 0))
    scale[scale < 1e-12] = 1.0
    z = (a - center) / scale
    z0 = (a0 - center) / scale
    model = Ridge(alpha=ALPHA).fit(
        z,
        y.loc[dates],
        sample_weight=weight,
    )
    # 標準化後の特徴量×係数。
    # 因果効果ではなく、当該予測の加算項。
    contributions = dict(zip(
        x.columns,
        (z0[0] * model.coef_).tolist(),
    ))
    return (
        float(model.predict(z0)[0]),
        dates,
        float(model.intercept_),
        contributions,
    )
def aggregate_weights(cells, target, month, known, names):
    # 過去120暦月。欠測を落としてから120件を選ぶ方式ではない。
    window = (
        cells.index >= month - pd.DateOffset(months=120)
    )
    use = (
        known
        & window
        & cells[names].notna().all(axis=1)
        & target.notna()
    )
    if use.sum() < MIN_TRAIN:
        return None
    a = cells.loc[use, names].to_numpy()
    b = target.loc[use].to_numpy()
    n = len(names)
    # 非負・合計1の実効集約重み。
    # BLS公式ウエイトではない。
    result = minimize(
        fun=lambda w: np.mean((a @ w - b) ** 2),
        x0=np.full(n, 1 / n),
        jac=lambda w: 2 * a.T @ (a @ w - b) / len(b),
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={
            "type": "eq",
            "fun": lambda w: w.sum() - 1,
            "jac": lambda w: np.ones_like(w),
        },
        options={
            "ftol": 1e-12,
            "maxiter": 300,
        },
    )
    if (
        not result.success
        or abs(result.x.sum() - 1) > 1e-7
    ):
        raise RuntimeError(
            "集約重みの推定に失敗: " + result.message
        )
    w = np.clip(result.x, 0, 1)
    return w / w.sum(), cells.index[use]
def forecast(panel, cells, mode, start, end):
    frames = {
        cell: features(panel, cells, cell, mode)
        for cell in PROXIES
    }
    forecasts = []
    detail = []
    for month in panel.loc[start:end].index:
        origin = panel.at[month, "origin_date"]
        if pd.isna(origin):
            continue
        # 過去の参照月、かつ正解が公表済み。
        known = (
            (panel.index < month)
            & (panel.release_date <= origin)
        )
        predictions = {}
        training_dates = {}
        for cell, (x, mandatory) in frames.items():
            fitted = fit_one(
                x, cells[cell], month, known, mandatory
            )
            if fitted is None:
                continue
            value, dates, intercept, contributions = fitted
            predictions[cell] = value
            training_dates[cell] = dates
            detail.append({
                "month": month,
                "model": mode,
                "cell": cell,
                "y": cells.at[month, cell],
                "pred": value,
                "n_train": len(dates),
                "latest_training_release":
                    panel.loc[dates, "release_date"].max(),
                "intercept": intercept,
                "contributions": json.dumps(contributions),
            })
        for target, names in TARGETS.items():
            if not set(names).issubset(predictions):
                continue
            fitted = aggregate_weights(
                cells,
                panel[target],
                month,
                known,
                names,
            )
            if fitted is None:
                continue
            weights, dates = fitted
            latest = max(
                [panel.loc[dates, "release_date"].max()]
                + [
                    panel.loc[
                        training_dates[cell], "release_date"
                    ].max()
                    for cell in names
                ]
            )
            assert latest <= origin
            # 当月の正解がNaNでも予測できる。
            row = {
                "month": month,
                "model": mode,
                "target": target,
                "origin_date": origin,
                "release_date":
                    panel.at[month, "release_date"],
                "latest_training_release": latest,
                "y": panel.at[month, target],
                "y_prev":
                    panel[target].shift(1).loc[month],
                "pred": float(sum(
                    weights[i] * predictions[cell]
                    for i, cell in enumerate(names)
                )),
            }
            for i, cell in enumerate(names):
                row[f"pred_{cell}"] = predictions[cell]
                row[f"weight_{cell}"] = weights[i]
            forecasts.append(row)
    return pd.DataFrame(forecasts), pd.DataFrame(detail)
def evaluate(predictions, cells, start):
    scores = []
    oracle = []
    for target, names in TARGETS.items():
        group = predictions[
            (predictions.target == target)
            & (predictions.month >= pd.Timestamp(start))
        ]
        groups = {
            model: frame.set_index("month").dropna(
                subset=["y", "pred", "y_prev"]
            )
            for model, frame in group.groupby("model")
        }
        if set(groups) != {"baseline", "bridge"}:
            raise ValueError("両モデルの評価予測が必要です")
        common = groups["baseline"].index.intersection(
            groups["bridge"].index
        )
        if len(common) == 0:
            raise ValueError("共通評価月がありません")
        for mode, frame in groups.items():
            d = frame.loc[common]
            error = d.pred - d.y
            onset = (d.y - d.y_prev).abs() >= 0.3
            big = (
                (d.y.abs() >= 0.5)
                & ((d.y - d.y.mean()).abs() > 1e-9)
            )
            scores.append({
                "target": target,
                "model": mode,
                "n": len(d),
                "rmse": float(
                    np.sqrt(np.mean(error ** 2))
                ),
                "mae": float(error.abs().mean()),
                "onset_n": int(onset.sum()),
                "onset_rmse": float(
                    np.sqrt(np.mean(error[onset] ** 2))
                ),
                "direction": float((
                    np.sign(d.pred - d.y_prev)
                    == np.sign(d.y - d.y_prev)
                ).mean()),
                "tracking_big": float((
                    (d.pred[big] - d.y.mean())
                    / (d.y[big] - d.y.mean())
                ).mean()),
                "std_ratio": float(
                    d.pred.std() / d.y.std()
                ),
            })
            # ここからは事後診断。
            # 当月実績を予測や学習へ戻さない。
            component_errors = {}
            for cell in names:
                component_errors[cell] = (
                    d[f"weight_{cell}"]
                    * (
                        d[f"pred_{cell}"]
                        - cells.loc[common, cell]
                    )
                )
            for cell in names + ["ALL"]:
                if cell == "ALL":
                    remove = sum(component_errors.values())
                else:
                    remove = component_errors[cell]
                adjusted_error = (error - remove).dropna()
                oracle.append({
                    "target": target,
                    "model": mode,
                    "replace_with_actual": cell,
                    "n": len(adjusted_error),
                    "rmse": float(np.sqrt(
                        np.mean(adjusted_error ** 2)
                    )),
                    "diagnostic_only": True,
                })
    return pd.DataFrame(scores), pd.DataFrame(oracle)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("data")
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("component_bridge_results"),
    )
    parser.add_argument(
        "--start", default="2016-01-01"
    )
    parser.add_argument(
        "--end", default="2026-10-01"
    )
    parser.add_argument(
        "--eval-start", default="2020-01-01"
    )
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit("空の出力ディレクトリを指定してください")
    panel, cells = load_data(args.data)
    forecasts = []
    details = []
    for mode in ("baseline", "bridge"):
        predictions, detail = forecast(
            panel, cells, mode, args.start, args.end
        )
        forecasts.append(predictions)
        details.append(detail)
    predictions = pd.concat(
        forecasts, ignore_index=True
    )
    scores, oracle = evaluate(
        predictions, cells, args.eval_start
    )
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "predictions": predictions,
        "components": pd.concat(details),
        "scores": scores,
        "oracle_diagnostic_only": oracle,
    }
    for name, frame in outputs.items():
        frame.to_csv(
            args.out / f"{name}.csv",
            index=False,
        )
    metadata = {
        "alpha": ALPHA,
        "min_train": MIN_TRAIN,
        "half_life": HALF_LIFE,
        "proxies": PROXIES,
        "targets": TARGETS,
        "evaluation_start": args.eval_start,
        "input_sha256": {
            name: hashlib.sha256(
                (args.data / name).read_bytes()
            ).hexdigest()
            for name in [
                "panel_auto.csv",
                "cells_first_release.csv",
            ]
        },
        "interpretation":
            "探索的比較。この評価結果によるモデル選択は行わない",
    }
    (args.out / "config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(scores.to_string(index=False))
if __name__ == "__main__":
    main()
