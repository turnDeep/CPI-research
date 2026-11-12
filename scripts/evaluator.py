"""評価器（物差し）— 探索側は変更禁止。config.yaml の定義を実装する。"""
import numpy as np


def metrics(y_true, y_pred, y_prev):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_prev = np.asarray(y_prev, dtype=float)
    # 欠測処理（2026-11-12 監査対応）: y・pred・y_prev のいずれかが非有限の月は、
    # モデル指標とナイーブ指標を同一月集合で比べるため、行ごと除外する（pairwise complete）。
    ok = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(y_prev)
    y_true, y_pred, y_prev = y_true[ok], y_pred[ok], y_prev[ok]
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    d_true = np.sign(y_true - y_prev)
    d_pred = np.sign(y_pred - y_prev)
    mask = d_true != 0
    dir_acc = float(np.mean(d_pred[mask] == d_true[mask])) if mask.any() else None
    return {"rmse": rmse, "mae": mae, "bias": bias, "dir_acc": dir_acc, "n": int(len(y_true))}


def naive_prev(y_series, origins):
    """前月の前月比をそのまま予測（物差し専用。候補にはならない）。"""
    return [y_series.shift(1).loc[o] for o in origins]


def mean_expanding(y_series, origins, min_months=12):
    out = []
    hist = y_series[y_series.index < origins[0]]
    vals = list(hist.values[-min_months:]) if len(hist) >= min_months else list(hist.values)
    pool = list(y_series.values)
    idx = list(y_series.index)
    pos = {t: i for i, t in enumerate(idx)}
    for o in origins:
        past = pool[:pos[o]]
        out.append(float(np.mean(past)) if past else np.nan)
    return out


def is_candidate(dev_rmse, oos_rmse, naive_dev_rmse, naive_oos_rmse):
    """候補条件: DEV・OOSの両方でナイーブを上回る（RMSEが小さい）こと。"""
    return bool(dev_rmse < naive_dev_rmse and oos_rmse < naive_oos_rmse)
