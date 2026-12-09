"""Rigorous walk-forward out-of-sample validation & n+1 price prediction engine.

Key safeguards against look-ahead leakage:
  1. Predicts next-day log return r_{t+1} = ln(P_{t+1} / P_t) so HKD and KRW assets share a
     scale-invariant target, then reconstructs P_hat_{t+1} = P_t * exp(r_hat_{t+1}).
  2. Walk-forward expanding-window CV splits strictly along unique `trade_date` boundaries:
     fold k trains ONLY on dates < split_date[k] and evaluates on dates in fold k.
  3. Compares Technical-Only baseline vs Sentiment+Technical Ensemble (Ridge + RandomForest +
     XGBoost + LightGBM) on identical out-of-sample folds.
  4. Performs an explicit holdout check on the most recent completed trading day `n` and
     generates the live forward forecast for `n+1`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from xgboost import XGBRegressor

from src.config.assets import EXCHANGE_CONFIG, AssetSpec
from src.features.feature_builder import ALL_FEATURES, TECHNICAL_FEATURES
from src.features.technicals import SupportResistanceResult

logger = logging.getLogger(__name__)


@dataclass
class OOSMetrics:
    """Out-of-sample validation summary for a given model configuration."""

    model_name: str
    n_oos_samples: int
    rmse_pct: float
    mae_pct: float
    directional_accuracy_pct: float
    rank_ic: float
    strategy_sharpe_ann: float
    hit_rate_nonzero_pct: float
    n_evaluation_dates: int = 0


@dataclass
class AssetForecast:
    """Complete per-ticker output required by Project Scope Steps 2-4."""

    ticker: str
    exchange: str
    asset_name: str
    local_name: str
    currency: str
    latest_trade_date: str
    current_price: float
    # Sentiment & social metrics
    social_mentions_10d: int
    distinct_social_sources: int
    source_1_name: str
    source_1_mentions: int
    source_1_sentiment: float
    source_2_name: str
    source_2_mentions: int
    source_2_sentiment: float
    source_3_name: str
    source_3_mentions: int
    source_3_sentiment: float
    news_count_10d: int
    social_sentiment_score: float
    news_sentiment_score: float
    composite_sentiment_score: float
    sentiment_label: str
    # Predictions & direction
    predicted_close_n1: float
    predicted_return_n1_pct: float
    direction: str
    confidence_low_n1: float
    confidence_high_n1: float
    # Actionable position & S/R levels
    position: str
    position_size_pct: float
    support_1: float
    support_2: float
    resistance_1: float
    resistance_2: float
    pivot_point: float
    volume_poc: float
    dist_to_support_pct: float
    dist_to_resistance_pct: float
    risk_reward_ratio: float
    regime_note: str
    # Most recent completed bar actual vs predicted check
    holdout_date: str
    holdout_actual_close: float
    holdout_predicted_close: float
    holdout_error_pct: float
    holdout_direction_correct: bool
    forecast_as_of_utc: str = ""
    forecast_model: str = "Sentiment + Technical Ensemble"
    band_method: str = "ATR scenario band (not a confidence interval)"
    target_close_utc: str = ""


@dataclass
class PredictionSuiteResult:
    """Full modeling output: OOS ablation metrics, predictions history, forecasts, and feature importances."""

    oos_metrics: List[OOSMetrics]
    oos_predictions_df: pd.DataFrame
    forecasts: List[AssetForecast]
    feature_importances: Dict[str, float] = field(default_factory=dict)
    validation_notes: List[str] = field(default_factory=list)
    fold_audit: List[dict] = field(default_factory=list)
    exchange_metrics: List[dict] = field(default_factory=list)


class _MultiModelEnsemble:
    """Scale-safe ensemble combining Ridge, RandomForest, XGBoost, and LightGBM."""

    def __init__(self, random_state: int = 42) -> None:
        self.scaler = RobustScaler()
        self.ridge = Ridge(alpha=15.0, random_state=random_state)
        self.rf = RandomForestRegressor(
            n_estimators=120,
            max_depth=4,
            min_samples_leaf=8,
            random_state=random_state,
            n_jobs=1,
        )
        self.xgb = XGBRegressor(
            n_jobs=1,
            n_estimators=120,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=random_state,
            verbosity=0,
        )
        self.lgbm = LGBMRegressor(
            n_jobs=1,
            n_estimators=120,
            max_depth=3,
            learning_rate=0.04,
            num_leaves=10,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=random_state,
            verbose=-1,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        X_scaled = self.scaler.fit_transform(X.to_numpy(dtype=float))
        self.ridge.fit(X_scaled, y)
        self.rf.fit(X, y)
        self.xgb.fit(X, y)
        self.lgbm.fit(X, y)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_scaled = self.scaler.transform(X.to_numpy(dtype=float))
        p_ridge = self.ridge.predict(X_scaled)
        p_rf = self.rf.predict(X)
        p_xgb = self.xgb.predict(X)
        p_lgbm = self.lgbm.predict(X)
        # Conservative shrinkage blend toward zero to prevent wild single-day extrapolations
        raw_blend = 0.25 * p_ridge + 0.25 * p_rf + 0.25 * p_xgb + 0.25 * p_lgbm
        return np.clip(raw_blend, -0.06, 0.06)

    def get_feature_importances(self, feature_names: List[str]) -> Dict[str, float]:
        imp = (
            np.abs(self.rf.feature_importances_)
            + np.abs(self.xgb.feature_importances_)
            + np.abs(self.lgbm.feature_importances_ / max(1.0, np.sum(np.abs(self.lgbm.feature_importances_))))
        ) / 3.0
        total = float(np.sum(imp)) or 1.0
        return {name: round(float(val / total), 4) for name, val in sorted(zip(feature_names, imp), key=lambda kv: -kv[1])}


def _evaluate_oos_array(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, dates=None) -> OOSMetrics:
    """Compute rigorous financial OOS metrics (returns expressed in %)."""
    err_pct = (np.expm1(y_true) - np.expm1(y_pred)) * 100.0
    rmse_pct = float(np.sqrt(np.mean(err_pct**2)))
    mae_pct = float(np.mean(np.abs(err_pct)))

    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0)
    nonzero_mask = np.abs(y_pred) > 0.001
    hit_nz = (
        float(np.mean((y_true[nonzero_mask] > 0) == (y_pred[nonzero_mask] > 0)) * 100.0)
        if np.any(nonzero_mask)
        else dir_acc
    )

    if len(y_true) >= 5 and np.std(y_pred) > 1e-9 and np.std(y_true) > 1e-9:
        ic_val = spearmanr(y_true, y_pred).statistic
        rank_ic = float(0.0 if np.isnan(ic_val) else ic_val)
    else:
        rank_ic = 0.0

    # Simple long/short return stream based on sign(y_pred)
    # Equal-weight daily, one-session positions; illustrative 10 bp round-trip cost.
    strat_ret = np.sign(y_pred) * np.expm1(y_true) - (np.abs(y_pred) > 0) * 0.001
    daily = pd.Series(strat_ret).groupby(np.asarray(dates) if dates is not None else np.arange(len(y_true))).mean()
    sharpe = float(daily.mean() / (daily.std(ddof=0) + 1e-9) * np.sqrt(252.0))

    return OOSMetrics(
        model_name=model_name,
        n_oos_samples=len(y_true),
        rmse_pct=round(rmse_pct, 4),
        mae_pct=round(mae_pct, 4),
        directional_accuracy_pct=round(dir_acc, 2),
        rank_ic=round(rank_ic, 4),
        strategy_sharpe_ann=round(sharpe, 2),
        hit_rate_nonzero_pct=round(hit_nz, 2),
        n_evaluation_dates=len(daily),
    )


def _walk_forward_cv(
    labeled_df: pd.DataFrame,
    feature_cols: List[str],
    model_name: str,
    n_splits: int = 5,
    min_train_dates: int = 25,
) -> Tuple[OOSMetrics, pd.DataFrame]:
    """Run expanding-window walk-forward CV strictly split along unique trade dates."""
    unique_dates = sorted(labeled_df["trade_date"].unique())
    if len(unique_dates) <= min_train_dates + 2:
        min_train_dates = max(10, len(unique_dates) // 2)

    eval_dates = unique_dates[min_train_dates:]
    if not eval_dates:
        raise ValueError("Insufficient trading dates for walk-forward out-of-sample validation.")

    chunks = np.array_split(eval_dates, min(n_splits, len(eval_dates)))
    oos_frames: List[pd.DataFrame] = []

    for fold_idx, test_dates in enumerate(chunks, start=1):
        test_date_set = set(pd.to_datetime(test_dates))
        cutoff_date = min(test_date_set)

        cutoff_utc = pd.Timestamp(labeled_df.loc[labeled_df["trade_date"].isin(test_date_set), "close_utc"].min())
        train_mask = (labeled_df["trade_date"] < cutoff_date) & (labeled_df["target_available_utc"] < cutoff_utc)
        test_mask = labeled_df["trade_date"].isin(test_date_set)

        train_df = labeled_df.loc[train_mask]
        test_df = labeled_df.loc[test_mask].copy()
        if train_df.empty or test_df.empty:
            continue

        model = _MultiModelEnsemble(random_state=42 + fold_idx)
        model.fit(train_df[feature_cols], train_df["target_log_return_n1"].to_numpy(dtype=float))
        pred_log_ret = model.predict(test_df[feature_cols])

        test_df["fold"] = fold_idx
        test_df["train_cutoff_utc"] = cutoff_utc
        test_df["train_max_label_utc"] = train_df["target_available_utc"].max()
        test_df["train_sentiment_rows"] = int(train_df["has_sentiment_data"].sum())
        test_df["train_sentiment_dates"] = train_df.loc[train_df["has_sentiment_data"] > 0, "trade_date"].nunique()
        test_df["pred_log_return_n1"] = pred_log_ret
        test_df["pred_close_n1"] = test_df["close"] * np.exp(pred_log_ret)
        test_df["pred_return_pct"] = (np.exp(pred_log_ret) - 1.0) * 100.0
        test_df["actual_return_pct"] = (np.exp(test_df["target_log_return_n1"]) - 1.0) * 100.0
        oos_frames.append(test_df)

    if not oos_frames:
        raise ValueError("No valid timestamp-safe validation folds.")
    oos_all = pd.concat(oos_frames, ignore_index=True)
    metrics = _evaluate_oos_array(
        model_name=model_name,
        y_true=oos_all["target_log_return_n1"].to_numpy(dtype=float),
        y_pred=oos_all["pred_log_return_n1"].to_numpy(dtype=float),
        dates=oos_all["trade_date"],
    )
    return metrics, oos_all


def _determine_position(
    pred_return_pct: float,
    composite_sentiment: float,
    sr: SupportResistanceResult,
    atr_pct: float,
) -> Tuple[str, float, str]:
    """Derive direction, actionable position, and vol-adjusted position size (%)."""
    threshold_pct = max(0.20, 0.15 * atr_pct * 100.0)
    blended_signal = 0.65 * pred_return_pct + 0.35 * (composite_sentiment * 1.5)

    if pred_return_pct >= threshold_pct and blended_signal > 0.15:
        direction = "UP"
        if composite_sentiment >= 0.15 and sr.risk_reward_ratio >= 1.1:
            position = "LONG (High Conviction)"
            size_pct = min(15.0, round(6.0 + 4.0 * abs(blended_signal), 1))
        elif composite_sentiment >= -0.05:
            position = "LONG (Tactical)"
            size_pct = min(10.0, round(4.0 + 2.5 * abs(blended_signal), 1))
        else:
            position = "FLAT / HOLD (Sentiment Divergence)"
            size_pct = 0.0
    elif pred_return_pct <= -threshold_pct and blended_signal < -0.15:
        direction = "DOWN"
        if composite_sentiment <= -0.15:
            position = "SHORT / REDUCE (High Conviction)"
            size_pct = min(12.0, round(5.0 + 3.5 * abs(blended_signal), 1))
        elif composite_sentiment <= 0.05:
            position = "SHORT / HEDGE (Tactical)"
            size_pct = min(8.0, round(3.0 + 2.0 * abs(blended_signal), 1))
        else:
            position = "FLAT / HOLD (Sentiment Divergence)"
            size_pct = 0.0
    else:
        direction = "UP" if pred_return_pct > 0.05 else ("DOWN" if pred_return_pct < -0.05 else "NEUTRAL")
        position = "FLAT / HOLD"
        size_pct = 0.0

    return direction, float(size_pct), position


def run_out_of_sample_and_forecast(
    panel_df: pd.DataFrame,
    assets: List[AssetSpec],
    sr_map: Dict[str, SupportResistanceResult],
    live_sentiment_map: Dict[str, Dict[str, float]],
) -> PredictionSuiteResult:
    """Run walk-forward OOS validation, holdout verification, and n+1 price forecasts."""
    panel_df = panel_df.sort_values(["ticker", "trade_date"]).copy()
    panel_df["close_utc"] = pd.to_datetime(panel_df["close_utc"], utc=True)
    if "target_available_utc" not in panel_df:
        panel_df["target_available_utc"] = panel_df.groupby("ticker")["close_utc"].shift(-1)
    panel_df["target_available_utc"] = pd.to_datetime(panel_df["target_available_utc"], utc=True)
    labeled_df = panel_df.dropna(subset=["target_log_return_n1", "target_close_n1"]).copy()
    if labeled_df.empty:
        raise ValueError("No labeled rows available for out-of-sample model training.")

    # 1. Ablation: Persistence Baseline vs Technical-Only vs Full Sentiment+Technical Ensemble
    tech_metrics, _ = _walk_forward_cv(
        labeled_df, TECHNICAL_FEATURES, model_name="Technical-Only Ensemble"
    )
    full_metrics, oos_df = _walk_forward_cv(
        labeled_df, ALL_FEATURES, model_name="Sentiment + Technical Ensemble"
    )

    baseline_preds = oos_df["log_return_1d"].fillna(0.0).to_numpy(dtype=float)
    baseline_metrics = _evaluate_oos_array(
        model_name="1-Day Return Persistence Baseline",
        y_true=oos_df["target_log_return_n1"].to_numpy(dtype=float),
        y_pred=baseline_preds,
        dates=oos_df["trade_date"],
    )

    zero_metrics = _evaluate_oos_array("Unchanged Price Baseline", oos_df["target_log_return_n1"].to_numpy(), np.zeros(len(oos_df)), oos_df["trade_date"])
    notes = ["Returns are simple-return errors. Sharpe uses equal-weight daily positions and 10 bp round-trip cost; execution at the observed close is an idealization.",
             "Forecast inputs stop at each asset's completed session close. Later sentiment is shown separately and is not retroactively injected into a close-time model.",
             "Publication-time historical sentiment is retrospective: present-day engagement and revised content may not have been available then. Forward archived forecasts are the stronger check.",
             "ATR bands are scenarios, not calibrated confidence intervals. Positions are heuristic examples."]
    fold_audit = oos_df.groupby("fold").agg(train_sentiment_rows=("train_sentiment_rows", "first"), train_sentiment_dates=("train_sentiment_dates", "first"), train_cutoff_utc=("train_cutoff_utc", "first"), train_max_label_utc=("train_max_label_utc", "first")).reset_index()
    fold_records = [{k: str(v) if isinstance(v, pd.Timestamp) else int(v) for k,v in r.items()} for r in fold_audit.to_dict("records")]
    if (fold_audit.train_sentiment_dates < 20).any():
        notes.append("INSUFFICIENT SENTIMENT HISTORY: at least one fold has fewer than 20 sentiment-bearing training dates. No validated sentiment advantage is claimed.")
    if full_metrics.rmse_pct >= min(tech_metrics.rmse_pct, zero_metrics.rmse_pct):
        notes.append("The sentiment model does not beat the best simpler baseline on OOS RMSE.")

    # 2. Final model fit on ALL completed labeled rows to forecast live n+1
    final_model = _MultiModelEnsemble(random_state=42)
    feat_importances = {}

    forecasts: List[AssetForecast] = []
    for asset in assets:
        sub = panel_df[panel_df["ticker"] == asset.ticker].sort_values("trade_date").reset_index(drop=True)
        latest_row = sub.iloc[[-1]].copy()

        # Close-time forecasts use the same feature definition as validation.
        live_sent = live_sentiment_map.get(asset.ticker, {})
        as_of = pd.Timestamp(latest_row["close_utc"].iloc[0])
        available = labeled_df[labeled_df["target_available_utc"] <= as_of]
        sentiment_dates = available.loc[available.has_sentiment_data > 0, "trade_date"].nunique()
        forecast_features = ALL_FEATURES if sentiment_dates >= 20 else TECHNICAL_FEATURES
        forecast_model = "Sentiment + Technical Ensemble" if sentiment_dates >= 20 else "Technical-only fallback (insufficient sentiment history)"
        final_model.fit(available[forecast_features], available["target_log_return_n1"].to_numpy(dtype=float))
        for key, value in final_model.get_feature_importances(forecast_features).items():
            feat_importances[key] = feat_importances.get(key, 0.0) + value / len(assets)

        pred_log_ret = float(final_model.predict(latest_row[forecast_features])[0])
        current_price = float(latest_row["close"].iloc[0])
        pred_close_n1 = float(current_price * np.exp(pred_log_ret))
        pred_ret_pct = float((np.exp(pred_log_ret) - 1.0) * 100.0)

        atr_pct = float(latest_row["atr_pct"].iloc[0])
        vol_band = max(atr_pct, 0.01)
        conf_low = float(pred_close_n1 * np.exp(-1.0 * vol_band))
        conf_high = float(pred_close_n1 * np.exp(1.0 * vol_band))

        sr = sr_map[asset.ticker]
        comp_sent = float(live_sent.get("composite_sentiment_10d", latest_row["composite_sentiment"].iloc[0]))
        soc_sent = float(live_sent.get("social_sentiment_10d", latest_row["social_sentiment_weighted"].iloc[0]))
        news_sent = float(live_sent.get("news_sentiment_10d", latest_row["news_sentiment_weighted"].iloc[0]))

        sent_lbl = "Bullish" if comp_sent >= 0.08 else ("Bearish" if comp_sent <= -0.08 else "Neutral")
        direction, pos_size, position = _determine_position(pred_ret_pct, float(latest_row["composite_sentiment"].iloc[0]), sr, atr_pct)

        # Latest completed holdout check from OOS predictions
        ticker_oos = oos_df[oos_df["ticker"] == asset.ticker].sort_values("trade_date")
        if not ticker_oos.empty:
            last_oos = ticker_oos.iloc[-1]
            h_date = pd.Timestamp(last_oos["target_available_utc"]).strftime("%Y-%m-%d")
            h_actual = float(last_oos["target_close_n1"])
            h_pred = float(last_oos["pred_close_n1"])
            h_err = float(((h_pred - h_actual) / h_actual) * 100.0)
            h_dir_ok = bool(np.sign(last_oos["target_log_return_n1"]) == np.sign(last_oos["pred_log_return_n1"]))
        else:
            raise ValueError(f"No holdout prediction for {asset.ticker}; cannot fabricate verification")

        from src.ingestion.market_data import exchange_calendar
        calendar = exchange_calendar(asset.exchange)
        next_session = calendar.date_to_session(pd.Timestamp(latest_row["trade_date"].iloc[0]) + pd.Timedelta(days=1), direction="next")
        target_close = calendar.session_close(next_session)

        forecasts.append(
            AssetForecast(
                ticker=asset.ticker,
                exchange=asset.exchange,
                asset_name=asset.name,
                local_name=asset.local_name,
                currency=EXCHANGE_CONFIG[asset.exchange].currency,
                latest_trade_date=pd.Timestamp(latest_row["trade_date"].iloc[0]).strftime("%Y-%m-%d"),
                current_price=round(current_price, 2),
                social_mentions_10d=int(live_sent.get("total_social_mentions_10d", 0)),
                distinct_social_sources=int(live_sent.get("distinct_social_sources", 0)),
                source_1_name=str(live_sent.get("source_1_name", EXCHANGE_CONFIG[asset.exchange].social_sources[0])),
                source_1_mentions=int(live_sent.get("source_1_mentions", 0)),
                source_1_sentiment=round(float(live_sent.get("source_1_sentiment", 0.0)), 3),
                source_2_name=str(live_sent.get("source_2_name", EXCHANGE_CONFIG[asset.exchange].social_sources[1])),
                source_2_mentions=int(live_sent.get("source_2_mentions", 0)),
                source_2_sentiment=round(float(live_sent.get("source_2_sentiment", 0.0)), 3),
                source_3_name=str(live_sent.get("source_3_name", EXCHANGE_CONFIG[asset.exchange].social_sources[2])),
                source_3_mentions=int(live_sent.get("source_3_mentions", 0)),
                source_3_sentiment=round(float(live_sent.get("source_3_sentiment", 0.0)), 3),
                news_count_10d=int(live_sent.get("total_news_10d", 0)),
                social_sentiment_score=round(soc_sent, 3),
                news_sentiment_score=round(news_sent, 3),
                composite_sentiment_score=round(comp_sent, 3),
                sentiment_label=sent_lbl,
                predicted_close_n1=round(pred_close_n1, 2),
                predicted_return_n1_pct=round(pred_ret_pct, 2),
                direction=direction,
                confidence_low_n1=round(conf_low, 2),
                confidence_high_n1=round(conf_high, 2),
                position=position,
                position_size_pct=pos_size,
                support_1=round(sr.nearest_support, 2),
                support_2=round(sr.secondary_support, 2),
                resistance_1=round(sr.nearest_resistance, 2),
                resistance_2=round(sr.secondary_resistance, 2),
                pivot_point=round(sr.pivot_point, 2),
                volume_poc=round(sr.volume_poc, 2),
                dist_to_support_pct=sr.dist_to_support_pct,
                dist_to_resistance_pct=sr.dist_to_resistance_pct,
                risk_reward_ratio=sr.risk_reward_ratio,
                regime_note=sr.regime_note,
                holdout_date=h_date,
                holdout_actual_close=round(h_actual, 2),
                holdout_predicted_close=round(h_pred, 2),
                holdout_error_pct=round(h_err, 2),
                holdout_direction_correct=h_dir_ok,
                forecast_as_of_utc=as_of.isoformat(),
                forecast_model=forecast_model,
                target_close_utc=target_close.isoformat(),
            )
        )

    from dataclasses import asdict
    exchange_metrics = []
    for exchange, rows in oos_df.groupby("exchange"):
        metric = _evaluate_oos_array(str(exchange), rows.target_log_return_n1.to_numpy(), rows.pred_log_return_n1.to_numpy(), rows.trade_date)
        exchange_metrics.append(asdict(metric))
    return PredictionSuiteResult(
        oos_metrics=[zero_metrics, baseline_metrics, tech_metrics, full_metrics],
        oos_predictions_df=oos_df,
        forecasts=forecasts,
        feature_importances=dict(sorted(feat_importances.items(), key=lambda kv: -kv[1])),
        validation_notes=notes,
        fold_audit=fold_records,
        exchange_metrics=exchange_metrics,
    )
