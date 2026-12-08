"""Technical indicators and multi-method Support & Resistance engine.

Combines:
  1. Fractal Swing High / Swing Low density clustering (weighted by touches & recency)
  2. Classic Floor Pivot Points (PP, S1, S2, R1, R2)
  3. Volume Profile (Point of Control, Value Area Low / High)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass
class SupportResistanceResult:
    """Comprehensive support & resistance profile for a single asset."""

    ticker: str
    current_price: float
    nearest_support: float
    secondary_support: float
    nearest_resistance: float
    secondary_resistance: float
    pivot_point: float
    volume_poc: float
    value_area_low: float
    value_area_high: float
    atr_14: float
    dist_to_support_pct: float
    dist_to_resistance_pct: float
    risk_reward_ratio: float
    regime_note: str


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking technical indicators on OHLCV DataFrame."""
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float).replace(0.0, np.nan).ffill().fillna(1.0)

    # EMAs & price ratios
    out["ema_10"] = close.ewm(span=10, adjust=False).mean()
    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["price_vs_ema10"] = (close / out["ema_10"]) - 1.0
    out["price_vs_ema20"] = (close / out["ema_20"]) - 1.0

    # RSI-14 (Wilder-style EWM)
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    out.loc[(loss == 0) & (gain > 0), "rsi_14"] = 100.0
    out.loc[(gain == 0) & (loss > 0), "rsi_14"] = 0.0

    # MACD histogram normalized by price
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_pct"] = ((macd - signal) / close).fillna(0.0)

    # ATR-14 & percentage volatility
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(14, min_periods=1).mean()
    out["atr_pct"] = (out["atr_14"] / close).fillna(0.02)

    # Bollinger Band position [0, 1+]
    sma20 = close.rolling(20, min_periods=5).mean()
    std20 = close.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    upper_bb = sma20 + 2.0 * std20
    lower_bb = sma20 - 2.0 * std20
    out["bb_position"] = ((close - lower_bb) / (upper_bb - lower_bb)).fillna(0.5).clip(-0.5, 1.5)

    # Multi-horizon momentum & volume surge
    out["momentum_3d"] = close.pct_change(3).fillna(0.0)
    out["momentum_5d"] = close.pct_change(5).fillna(0.0)
    out["volatility_10d"] = out["log_return_1d"].rolling(10, min_periods=3).std().fillna(0.02)
    vol_ma20 = volume.rolling(20, min_periods=5).mean()
    out["volume_ratio_20"] = (volume / vol_ma20).fillna(1.0).clip(0.1, 10.0)
    out["intraday_range_pct"] = ((high - low) / close).fillna(0.0)

    return out


def _cluster_levels(levels: List[Tuple[float, float]], tolerance: float) -> List[Tuple[float, float]]:
    """Cluster nearby price levels within `tolerance` and return sorted (weighted_level, score)."""
    if not levels:
        return []
    sorted_lvls = sorted(levels, key=lambda x: x[0])
    clusters: List[List[Tuple[float, float]]] = [[sorted_lvls[0]]]
    for lvl, weight in sorted_lvls[1:]:
        cluster_mean = np.mean([x[0] for x in clusters[-1]])
        if abs(lvl - cluster_mean) <= tolerance:
            clusters[-1].append((lvl, weight))
        else:
            clusters.append([(lvl, weight)])

    merged: List[Tuple[float, float]] = []
    for cl in clusters:
        total_w = sum(w for _, w in cl)
        w_price = sum(p * w for p, w in cl) / total_w
        merged.append((float(w_price), float(total_w)))
    return merged


def _compute_volume_profile(df: pd.DataFrame, n_bins: int = 24) -> Tuple[float, float, float]:
    """Estimate Volume Profile Point-of-Control (POC) and 70% Value Area (VAL, VAH)."""
    window = df.tail(60)
    lows = window["low"].to_numpy(dtype=float)
    highs = window["high"].to_numpy(dtype=float)
    closes = window["close"].to_numpy(dtype=float)
    vols = window["volume"].to_numpy(dtype=float)

    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    if p_max <= p_min:
        c = float(closes[-1])
        return c, c * 0.98, c * 1.02

    edges = np.linspace(p_min, p_max, n_bins + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    hist_vol = np.zeros(n_bins, dtype=float)
    for c, v in zip(closes, vols):
        idx = int(np.clip(np.searchsorted(edges, c, side="right") - 1, 0, n_bins - 1))
        hist_vol[idx] += max(0.0, float(v))

    if hist_vol.sum() <= 0:
        c = float(closes[-1])
        return c, float(np.percentile(lows, 25)), float(np.percentile(highs, 75))

    poc_idx = int(np.argmax(hist_vol))
    poc = float(bin_centers[poc_idx])

    # Expand around POC until >= 70% of volume is captured
    target = 0.70 * float(hist_vol.sum())
    lo_i, hi_i = poc_idx, poc_idx
    cum_vol = float(hist_vol[poc_idx])
    while cum_vol < target and (lo_i > 0 or hi_i < n_bins - 1):
        left_v = hist_vol[lo_i - 1] if lo_i > 0 else -1.0
        right_v = hist_vol[hi_i + 1] if hi_i < n_bins - 1 else -1.0
        if right_v >= left_v and hi_i < n_bins - 1:
            hi_i += 1
            cum_vol += float(hist_vol[hi_i])
        elif lo_i > 0:
            lo_i -= 1
            cum_vol += float(hist_vol[lo_i])
        else:
            break

    return poc, float(edges[lo_i]), float(edges[hi_i + 1])


def compute_support_resistance(df: pd.DataFrame, ticker: str) -> SupportResistanceResult:
    """Compute multi-method Support & Resistance levels for the latest bar of `df`."""
    work = df if "atr_14" in df.columns else add_technical_indicators(df)
    recent = work.tail(60).reset_index(drop=True)

    current_price = float(recent["close"].iloc[-1])
    atr = float(recent["atr_14"].iloc[-1]) if pd.notna(recent["atr_14"].iloc[-1]) else current_price * 0.02
    atr = max(atr, current_price * 0.005)

    # 1. Classic Floor Pivot Points from most recent session
    last_h = float(recent["high"].iloc[-1])
    last_l = float(recent["low"].iloc[-1])
    last_c = float(recent["close"].iloc[-1])
    pp = (last_h + last_l + last_c) / 3.0
    piv_r1 = 2.0 * pp - last_l
    piv_s1 = 2.0 * pp - last_h
    piv_r2 = pp + (last_h - last_l)
    piv_s2 = pp - (last_h - last_l)

    # 2. Swing Fractal Highs & Lows (2-bar wings on either side)
    highs = recent["high"].to_numpy(dtype=float)
    lows = recent["low"].to_numpy(dtype=float)
    n = len(recent)

    support_candidates: List[Tuple[float, float]] = [(piv_s1, 1.2), (piv_s2, 1.0)]
    resistance_candidates: List[Tuple[float, float]] = [(piv_r1, 1.2), (piv_r2, 1.0)]

    for i in range(2, n - 2):
        recency_w = 0.6 + 0.8 * (i / max(1, n - 1))
        if highs[i] >= highs[i - 1] and highs[i] >= highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]:
            resistance_candidates.append((float(highs[i]), recency_w))
        if lows[i] <= lows[i - 1] and lows[i] <= lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
            support_candidates.append((float(lows[i]), recency_w))

    # 3. Volume Profile POC / VAL / VAH
    poc, val, vah = _compute_volume_profile(recent)
    if val < current_price:
        support_candidates.append((val, 1.4))
    if poc < current_price:
        support_candidates.append((poc, 1.5))
    elif poc > current_price:
        resistance_candidates.append((poc, 1.5))
    if vah > current_price:
        resistance_candidates.append((vah, 1.4))

    tol = 0.85 * atr
    merged_supports = [
        lvl for lvl, _ in _cluster_levels(support_candidates, tol) if lvl < current_price * 0.997
    ]
    merged_resistances = [
        lvl for lvl, _ in _cluster_levels(resistance_candidates, tol) if lvl > current_price * 1.003
    ]

    merged_supports = sorted(merged_supports, reverse=True)  # closest below current price first
    merged_resistances = sorted(merged_resistances)  # closest above current price first

    s1 = merged_supports[0] if len(merged_supports) >= 1 else min(piv_s1, current_price - 1.2 * atr)
    s2 = merged_supports[1] if len(merged_supports) >= 2 else min(s1 - 1.2 * atr, float(np.min(lows)))
    r1 = merged_resistances[0] if len(merged_resistances) >= 1 else max(piv_r1, current_price + 1.2 * atr)
    r2 = merged_resistances[1] if len(merged_resistances) >= 2 else max(r1 + 1.2 * atr, float(np.max(highs)))

    dist_s_pct = ((current_price - s1) / current_price) * 100.0
    dist_r_pct = ((r1 - current_price) / current_price) * 100.0
    rr_ratio = float(dist_r_pct / max(dist_s_pct, 0.25))

    if current_price > vah:
        regime = "Above Value Area (Breakout Zone)"
    elif current_price < val:
        regime = "Below Value Area (Oversold / Support Test)"
    elif dist_s_pct < dist_r_pct * 0.7:
        regime = "Near Support Cushion"
    elif dist_r_pct < dist_s_pct * 0.7:
        regime = "Testing Overhead Resistance"
    else:
        regime = "Mid-Range Consolidation"

    return SupportResistanceResult(
        ticker=ticker,
        current_price=round(current_price, 4),
        nearest_support=round(float(s1), 4),
        secondary_support=round(float(s2), 4),
        nearest_resistance=round(float(r1), 4),
        secondary_resistance=round(float(r2), 4),
        pivot_point=round(float(pp), 4),
        volume_poc=round(float(poc), 4),
        value_area_low=round(float(val), 4),
        value_area_high=round(float(vah), 4),
        atr_14=round(float(atr), 4),
        dist_to_support_pct=round(float(dist_s_pct), 2),
        dist_to_resistance_pct=round(float(dist_r_pct), 2),
        risk_reward_ratio=round(rr_ratio, 2),
        regime_note=regime,
    )
