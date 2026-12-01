#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
美股期权微观结构与流动性踩踏监控仪表盘 - 每日数据抓取与量化判定后端
File: scripts/update_market_data.py
Dependencies: pip install yfinance pandas numpy requests
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("MicrostructureMonitor")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OVERRIDES_PATH = PROJECT_ROOT / "data" / "manual_overrides.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "market_data.json"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/csv,text/plain,*/*",
}

CBOE_CSV_BASE = "https://cdn.cboe.com/api/global/us_indices/daily_prices"
CBOE_DAILY_OPT_URL = (
    "https://cdn.cboe.com/data/us/options/market_statistics/daily/{date}_daily_options"
)

DISPERSION_BASKET: Dict[str, float] = {
    "NVDA": 0.18,
    "AAPL": 0.17,
    "MSFT": 0.17,
    "AMZN": 0.11,
    "META": 0.09,
    "GOOGL": 0.10,
    "AVGO": 0.09,
    "TSLA": 0.09,
}
EQUITY_PC_TICKERS: List[str] = [
    "NVDA", "AAPL", "TSLA", "MSFT", "AMZN", "META", "AMD", "GOOGL"
]
INDEX_PC_TICKERS: List[str] = ["^SPX", "SPY", "QQQ", "IWM"]


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def lerp_norm(val: float, start: float, end: float) -> float:
    if abs(end - start) < 1e-9:
        return 0.0
    ratio = (val - start) / (end - start)
    return clamp(ratio, 0.0, 1.0)


def extract_close_series(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            sub = df["Close"]
            if isinstance(sub, pd.DataFrame):
                return sub.iloc[:, 0].dropna()
            return sub.dropna()
    if "Close" in df.columns:
        col = df["Close"]
        if isinstance(col, pd.DataFrame):
            return col.iloc[:, 0].dropna()
        return col.dropna()
    return pd.Series(dtype=float)


def fetch_yf_history(ticker: str, period: str = "3mo") -> pd.Series:
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period=period, auto_adjust=False)
        series = extract_close_series(hist)
        if not series.empty:
            series.index = pd.to_datetime(series.index).tz_localize(None).normalize()
            series = series[~series.index.duplicated(keep="last")].sort_index()
        return series
    except Exception as exc:
        logger.warning("yfinance 拉取 %s 失败: %s", ticker, exc)
        return pd.Series(dtype=float)


def fetch_cboe_csv_series(index_code: str) -> pd.Series:
    url = f"{CBOE_CSV_BASE}/{index_code}_History.csv"
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=10)
        if resp.status_code != 200 or not resp.text.strip():
            return pd.Series(dtype=float)
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [str(c).strip().upper() for c in df.columns]
        date_col = "DATE" if "DATE" in df.columns else df.columns[0]
        val_col = "CLOSE" if "CLOSE" in df.columns else index_code.upper()
        if val_col not in df.columns:
            val_col = df.columns[-1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).sort_values(date_col)
        series = pd.Series(df[val_col].values, index=df[date_col].dt.normalize())
        return series.tail(90)
    except Exception as exc:
        logger.warning("CBOE 官方 CSV (%s) 拉取失败: %s", index_code, exc)
        return pd.Series(dtype=float)


def get_index_with_fallback(
    yf_tickers: List[str], cboe_code: Optional[str] = None
) -> Tuple[pd.Series, str]:
    for sym in yf_tickers:
        s = fetch_yf_history(sym, period="3mo")
        if not s.empty:
            return s, f"yfinance ({sym})"
    if cboe_code:
        s = fetch_cboe_csv_series(cboe_code)
        if not s.empty:
            return s, f"CBOE CDN ({cboe_code})"
    return pd.Series(dtype=float), "missing"


def estimate_dspx_and_vixeq(
    spx_series: pd.Series, vix_latest: float
) -> Tuple[float, float, str]:
    spx_ret = spx_series.pct_change().dropna().tail(20)
    spx_rv = float(spx_ret.std() * math.sqrt(252) * 100.0) if len(spx_ret) >= 10 else vix_latest

    weighted_var_sum = 0.0
    weight_total = 0.0
    for ticker, w in DISPERSION_BASKET.items():
        s = fetch_yf_history(ticker, period="2mo")
        ret = s.pct_change().dropna().tail(20)
        if len(ret) >= 10:
            rv = float(ret.std() * math.sqrt(252) * 100.0)
            weighted_var_sum += w * (rv ** 2)
            weight_total += w

    if weight_total > 0 and spx_rv > 1.0:
        avg_stock_rv = math.sqrt(weighted_var_sum / weight_total)
        vrp_multiplier = clamp(vix_latest / spx_rv, 0.80, 1.85)
        est_vixeq = avg_stock_rv * vrp_multiplier * 0.92
    else:
        est_vixeq = math.sqrt((vix_latest ** 2) + (32.0 ** 2))

    est_vixeq = clamp(est_vixeq, vix_latest * 1.15, 95.0)
    est_dspx = math.sqrt(max(144.0, (est_vixeq ** 2) - (vix_latest ** 2)))
    vixeq_vix_ratio = round((0.97 * est_vixeq) / max(vix_latest, 1.0), 2)
    return round(est_dspx, 1), vixeq_vix_ratio, "截面波动率离散度替代公式 (模型估算)"


def fetch_cboe_put_call_ratios(
    trading_date: str, vix_latest: float
) -> Tuple[float, float, float, str]:
    try:
        dt_obj = pd.to_datetime(trading_date)
        candidate_dates = [
            (dt_obj - pd.Timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in range(0, 4)
        ]
        for d_str in candidate_dates:
            url = CBOE_DAILY_OPT_URL.format(date=d_str)
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=8)
            if resp.status_code == 200:
                payload = resp.json()
                ratios = payload.get("ratios", [])
                ratio_map = {
                    str(item.get("name", "")).upper(): float(item.get("value"))
                    for item in ratios
                    if item.get("value") is not None
                }
                eq_pc = ratio_map.get("EQUITY PUT/CALL RATIO")
                idx_pc = ratio_map.get("INDEX PUT/CALL RATIO")
                tot_pc = ratio_map.get("TOTAL PUT/CALL RATIO")
                if eq_pc and idx_pc and tot_pc:
                    return (
                        round(eq_pc, 2),
                        round(tot_pc, 2),
                        round(idx_pc, 2),
                        f"CBOE Daily Stats ({d_str})",
                    )
    except Exception as exc:
        logger.info("CBOE 每日统计接口未命中，切换至 yfinance 期权链聚合: %s", exc)

    def aggregate_pc_from_chains(tickers: List[str]) -> Optional[float]:
        total_puts_vol, total_calls_vol = 0.0, 0.0
        total_puts_oi, total_calls_oi = 0.0, 0.0
        for sym in tickers:
            try:
                tk = yf.Ticker(sym)
                exps = tk.options
                if not exps:
                    continue
                for exp in exps[:2]:
                    chain = tk.option_chain(exp)
                    p_vol = pd.to_numeric(chain.puts["volume"], errors="coerce").fillna(0).sum()
                    c_vol = pd.to_numeric(chain.calls["volume"], errors="coerce").fillna(0).sum()
                    p_oi = pd.to_numeric(chain.puts["openInterest"], errors="coerce").fillna(0).sum()
                    c_oi = pd.to_numeric(chain.calls["openInterest"], errors="coerce").fillna(0).sum()
                    total_puts_vol += float(p_vol)
                    total_calls_vol += float(c_vol)
                    total_puts_oi += float(p_oi)
                    total_calls_oi += float(c_oi)
            except Exception:
                continue

        if total_calls_vol > 1000:
            return total_puts_vol / total_calls_vol
        if total_calls_oi > 1000:
            return (total_puts_oi / total_calls_oi) * 0.90
        return None

    eq_raw = aggregate_pc_from_chains(EQUITY_PC_TICKERS)
    idx_raw = aggregate_pc_from_chains(INDEX_PC_TICKERS)

    if eq_raw is not None and idx_raw is not None:
        eq_pc = clamp(round(eq_raw, 2), 0.35, 1.60)
        idx_pc = clamp(round(idx_raw, 2), 0.65, 2.20)
        tot_pc = clamp(round(0.58 * eq_pc + 0.42 * idx_pc, 2), 0.55, 1.85)
        return eq_pc, tot_pc, idx_pc, "yfinance 期权链成交量聚合"

    vix_excess = max(0.0, vix_latest - 16.0)
    eq_pc = round(clamp(0.54 + 0.015 * vix_excess, 0.45, 1.15), 2)
    idx_pc = round(clamp(0.92 + 0.020 * vix_excess, 0.80, 1.65), 2)
    tot_pc = round(0.58 * eq_pc + 0.42 * idx_pc, 2)
    return eq_pc, tot_pc, idx_pc, "波动率状态校准估算 (模型估算)"


def load_manual_overrides(path: Path) -> Dict[str, Any]:
    if not path.exists():
        logger.info("未找到人工覆盖文件 %s，将全部启用自动抓取与模型估算", path)
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("解析 %s 失败 (%s)，忽略人工覆盖", path, exc)
        return {}


def estimate_dealer_metrics_regression(
    spx_ret_1d_pct: float,
    spx_ma20_dist_pct: float,
    vix: float,
    vix_chg_1d_pct: float,
    vix_vxv: float,
    vix9d_vix: float,
) -> Dict[str, float]:
    vix_excess = vix - 20.0
    inv_intensity = max(0.0, vix_vxv - 0.98) * 100.0
    short_inv = (vix9d_vix - 1.00) * 100.0

    est_gex = (
        8.0
        + 7.5 * spx_ma20_dist_pct
        + 6.0 * spx_ret_1d_pct
        - 5.8 * vix_excess
        - 0.8 * vix_chg_1d_pct
        - 3.2 * inv_intensity
    )
    est_gex = round(clamp(est_gex, -130.0, 130.0), 1)

    est_agg_gamma = (
        0.068 * est_gex
        - 0.08 * inv_intensity
        + 0.15 * spx_ret_1d_pct
    )
    est_agg_gamma = round(clamp(est_agg_gamma, -10.0, 10.0), 1)

    est_net_delta = (
        0.55 * est_gex
        + 8.5 * spx_ret_1d_pct
        - 1.8 * vix_chg_1d_pct
        - 3.5 * inv_intensity
        - 2.0 * max(0.0, short_inv)
    )
    est_net_delta = round(clamp(est_net_delta, -150.0, 150.0), 0)

    return {
        "spx_gex": est_gex,
        "dealer_agg_gamma": est_agg_gamma,
        "net_delta_flow": est_net_delta,
    }


def resolve_dealer_exposures(
    trading_date: str,
    overrides: Dict[str, Any],
    regression_fallback: Dict[str, float],
) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
    override_date = str(overrides.get("date", "")).strip()
    date_matched = override_date == trading_date
    manual_dealer = overrides.get("dealer_metrics", {}) if isinstance(overrides.get("dealer_metrics"), dict) else {}

    values: Dict[str, float] = {}
    meta: Dict[str, Dict[str, Any]] = {}

    for key in ("spx_gex", "dealer_agg_gamma", "net_delta_flow"):
        raw_val = manual_dealer.get(key)
        if date_matched and raw_val is not None:
            values[key] = float(raw_val)
            meta[key] = {
                "is_estimated": False,
                "tag": "",
                "source": f"SpotGamma 人工录入 ({override_date})",
            }
        else:
            values[key] = float(regression_fallback[key])
            meta[key] = {
                "is_estimated": True,
                "tag": "(模型估算)",
                "source": "SPX/VIX/期限倒挂多因子回归 (模型估算)",
            }

    return values, meta


def evaluate_metric_statuses(
    m: Dict[str, float], nvda_support: float = 150.0
) -> Dict[str, Dict[str, str]]:
    statuses: Dict[str, Tuple[str, str]] = {}

    if m["vixeq_vix"] < 2.00:
        statuses["vixeq_vix"] = ("danger", "触发红线")
    elif m["vixeq_vix"] <= 2.20:
        statuses["vixeq_vix"] = ("warning", "警戒")
    else:
        statuses["vixeq_vix"] = ("normal", "正常")

    if m["dspx"] >= 40.0:
        statuses["dspx"] = ("danger", "触发红线")
    elif m["dspx"] >= 33.0:
        statuses["dspx"] = ("warning", "警戒")
    else:
        statuses["dspx"] = ("normal", "正常")

    if m["nvda_price"] < nvda_support:
        statuses["nvda_price"] = ("danger", "触发红线")
    elif m["nvda_price"] <= nvda_support * 1.035:
        statuses["nvda_price"] = ("warning", "警戒")
    else:
        statuses["nvda_price"] = ("normal", "正常")

    if m["vix"] > 28.0:
        statuses["vix"] = ("danger", "触发红线")
    elif m["vix"] >= 20.0:
        statuses["vix"] = ("warning", "警戒")
    else:
        statuses["vix"] = ("normal", "正常")

    if m["vvix"] >= 120.0:
        statuses["vvix"] = ("danger", "触发红线")
    elif m["vvix"] >= 110.0:
        statuses["vvix"] = ("warning", "警戒")
    else:
        statuses["vvix"] = ("normal", "正常")

    if m["vix_vxv"] > 1.00:
        statuses["vix_vxv"] = ("danger", "触发红线")
    elif m["vix_vxv"] >= 0.95:
        statuses["vix_vxv"] = ("warning", "警戒")
    else:
        statuses["vix_vxv"] = ("normal", "正常")

    if m["vix9d_vix"] > 1.00:
        statuses["vix9d_vix"] = ("danger", "触发红线")
    elif m["vix9d_vix"] >= 0.95:
        statuses["vix9d_vix"] = ("warning", "警戒")
    else:
        statuses["vix9d_vix"] = ("normal", "正常")

    if (m["vix"] >= 25.0 and m["skew"] <= 145.0) or m["skew"] >= 168.0:
        statuses["skew"] = ("danger", "触发红线")
    elif m["skew"] >= 158.0:
        statuses["skew"] = ("warning", "警戒")
    else:
        statuses["skew"] = ("normal", "正常")

    if m["equity_pc"] > 0.80:
        statuses["equity_pc"] = ("danger", "触发红线")
    elif m["equity_pc"] >= 0.68:
        statuses["equity_pc"] = ("warning", "警戒")
    else:
        statuses["equity_pc"] = ("normal", "正常")

    if m["total_pc"] > 1.25:
        statuses["total_pc"] = ("danger", "触发红线")
    elif m["total_pc"] >= 0.95:
        statuses["total_pc"] = ("warning", "警戒")
    else:
        statuses["total_pc"] = ("normal", "正常")

    if m["index_pc"] > 1.25:
        statuses["index_pc"] = ("danger", "触发红线")
    elif m["index_pc"] >= 1.05:
        statuses["index_pc"] = ("warning", "警戒")
    else:
        statuses["index_pc"] = ("normal", "正常")

    if m["spx_gex"] < -30.0:
        statuses["spx_gex"] = ("danger", "触发红线")
    elif m["spx_gex"] < 0.0:
        statuses["spx_gex"] = ("warning", "警戒")
    else:
        statuses["spx_gex"] = ("normal", "正常")

    if m["dealer_agg_gamma"] < -2.0:
        statuses["dealer_agg_gamma"] = ("danger", "触发红线")
    elif m["dealer_agg_gamma"] < 0.0:
        statuses["dealer_agg_gamma"] = ("warning", "警戒")
    else:
        statuses["dealer_agg_gamma"] = ("normal", "正常")

    if m["net_delta_flow"] < -30.0:
        statuses["net_delta_flow"] = ("danger", "触发红线")
    elif m["net_delta_flow"] < 0.0:
        statuses["net_delta_flow"] = ("warning", "警戒")
    else:
        statuses["net_delta_flow"] = ("normal", "正常")

    return {
        k: {"level": lvl, "label": lbl}
        for k, (lvl, lbl) in statuses.items()
    }


def compute_stress_index(
    m: Dict[str, float], nvda_support: float = 150.0
) -> Tuple[int, Dict[str, float]]:
    s_vixeq = lerp_norm(m["vixeq_vix"], 2.30, 1.40) * 8.0
    s_dspx = lerp_norm(m["dspx"], 25.0, 45.0) * 3.0
    s_nvda = lerp_norm(m["nvda_price"], nvda_support * 1.0667, nvda_support * 0.8667) * 4.0
    dim1 = s_vixeq + s_dspx + s_nvda

    s_vix = lerp_norm(m["vix"], 14.0, 33.0) * 15.0
    s_vvix = lerp_norm(m["vvix"], 85.0, 135.0) * 10.0
    dim2 = s_vix + s_vvix

    s_vix_vxv = lerp_norm(m["vix_vxv"], 0.88, 1.10) * 9.0
    s_vix9d = lerp_norm(m["vix9d_vix"], 0.88, 1.10) * 7.0
    if m["vix"] >= 25.0 and m["skew"] <= 148.0:
        s_skew = lerp_norm(m["skew"], 152.0, 128.0) * 4.0
    else:
        s_skew = lerp_norm(m["skew"], 145.0, 170.0) * 4.0
    dim3 = s_vix_vxv + s_vix9d + s_skew

    s_eq_pc = lerp_norm(m["equity_pc"], 0.50, 0.95) * 5.0
    s_tot_pc = lerp_norm(m["total_pc"], 0.75, 1.40) * 5.0
    s_idx_pc = lerp_norm(m["index_pc"], 0.85, 1.50) * 5.0
    dim4 = s_eq_pc + s_tot_pc + s_idx_pc

    s_gex = lerp_norm(m["spx_gex"], 40.0, -120.0) * 9.0
    s_agg = lerp_norm(m["dealer_agg_gamma"], 4.0, -9.5) * 9.0
    s_delta = lerp_norm(m["net_delta_flow"], 50.0, -140.0) * 7.0
    dim5 = s_gex + s_agg + s_delta

    total_raw = clamp(dim1 + dim2 + dim3 + dim4 + dim5, 0.0, 100.0)
    breakdown = {
        "dispersion_correlation": round(dim1, 2),
        "volatility_liquidity": round(dim2, 2),
        "term_structure_skew": round(dim3, 2),
        "options_flow_pc": round(dim4, 2),
        "dealer_hedging_flow": round(dim5, 2),
    }
    return int(round(total_raw)), breakdown


def evaluate_checklist(
    m: Dict[str, float], is_monthly_opex: bool = False
) -> Dict[str, Any]:
    risk_items = [
        {
            "id": "risk_1",
            "title": "个股 P/C 突破 0.80 且全市场 P/C 冲击 1.25",
            "subtitle": "确认高估值/拥挤个股去杠杆向全市场扩散",
            "triggered": bool(m["equity_pc"] > 0.80 and m["total_pc"] >= 1.25),
        },
        {
            "id": "risk_2",
            "title": "指数 P/C 放量站稳 1.25 上方（机构全面宏观防御）",
            "subtitle": "连续突破基准线，标志宏观对冲全面打开",
            "triggered": bool(m["index_pc"] >= 1.25),
        },
        {
            "id": "risk_3",
            "title": "SPX Dealer Agg Gamma 有效跌破 -8.6B 历史底线",
            "subtitle": "做市商流动性缓冲彻底击穿历史极值区间",
            "triggered": bool(m["dealer_agg_gamma"] < -8.6),
        },
        {
            "id": "risk_4",
            "title": "VIX > 28、VIX/VXV > 1.00 且 VVIX 持续跃居 110 上方",
            "subtitle": "Vanna 顺风持续恶化，对冲工具维持挤兑状态",
            "triggered": bool(
                m["vix"] > 28.0 and m["vix_vxv"] > 1.00 and m["vvix"] > 110.0
            ),
        },
    ]

    repair_items = [
        {
            "id": "repair_1",
            "title": "月度 OPEX 交割日落地，Net Delta 与 GEX 出现周期性重置回拉",
            "subtitle": "SPX GEX 收窄至 -30B 以上或 Net Delta 回升至零轴上方",
            "triggered": bool(
                m["spx_gex"] >= -30.0
                or m["net_delta_flow"] >= 0.0
                or (is_monthly_opex and m["net_delta_flow"] >= -20.0)
            ),
        },
        {
            "id": "repair_2",
            "title": "VVIX 率先跌回 110 红线下方（尾险挤兑降温）",
            "subtitle": "对 VIX 看涨期权的恐慌性抢筹退潮",
            "triggered": bool(m["vvix"] < 110.0),
        },
        {
            "id": "repair_3",
            "title": "VIX/VXV 与 VIX9D/VIX 双双回落至 1.00 以下（解除 Vanna 倒挂条件）",
            "subtitle": "波动率期限结构由 Backwardation 恢复至 Contango",
            "triggered": bool(m["vix_vxv"] < 1.00 and m["vix9d_vix"] < 1.00),
        },
        {
            "id": "repair_4",
            "title": "VIXEQ/VIX 在 1.6 附近止跌企稳，隐含相关性停止飙升",
            "subtitle": "离散交易平仓止血（VIXEQ/VIX >= 1.70 且 VIX < 25）",
            "triggered": bool(m["vixeq_vix"] >= 1.70 and m["vix"] < 25.0),
        },
    ]

    risk_count = sum(1 for item in risk_items if item["triggered"])
    repair_count = sum(1 for item in repair_items if item["triggered"])

    return {
        "risk_triggered_count": risk_count,
        "risk_total": len(risk_items),
        "repair_triggered_count": repair_count,
        "repair_total": len(repair_items),
        "risk_items": risk_items,
        "repair_items": repair_items,
    }


def evaluate_stage_and_chain(
    m: Dict[str, float],
    stress_index: int,
    checklist: Dict[str, Any],
    is_monthly_opex: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    is_stage4_repair = (
        (is_monthly_opex or m["spx_gex"] < 15.0)
        and m["spx_gex"] >= -45.0
        and m["net_delta_flow"] >= -15.0
        and m["vvix"] < 110.0
        and m["vix_vxv"] < 1.00
        and m["vix9d_vix"] < 1.00
        and 16.5 <= m["vix"] < 28.0
        and checklist["repair_triggered_count"] >= 2
    )

    is_stage3_stampede = (
        (m["vix"] >= 28.0 and (m["vix_vxv"] >= 1.00 or m["vix9d_vix"] >= 1.00))
        or (m["spx_gex"] <= -50.0 and m["dealer_agg_gamma"] <= -4.0 and m["vvix"] >= 110.0)
        or stress_index >= 65
    )

    is_stage2_warning = (
        m["skew"] >= 158.0
        or m["equity_pc"] >= 0.78
        or m["vixeq_vix"] < 2.00
        or m["vvix"] >= 105.0
        or m["spx_gex"] < 0.0
        or stress_index >= 35
    )

    if is_stage4_repair:
        active_stage = 4
        badge_text = "阶段四：极端出清与反向 Vanna 修复期"
        macro_upgraded = False
    elif is_stage3_stampede:
        active_stage = 3
        macro_upgraded = bool(
            m["dealer_agg_gamma"] < -8.6
            or (m["index_pc"] >= 1.25 and m["total_pc"] >= 1.25)
            or stress_index >= 85
        )
        badge_text = (
            "阶段三（升级）：宏观全面防御与流动性击穿期"
            if macro_upgraded
            else "阶段三：负反馈翻转与 Vanna 踩踏加速期"
        )
    elif is_stage2_warning:
        active_stage = 2
        badge_text = "阶段二：拥挤见顶与先遣撤退期"
        macro_upgraded = False
    else:
        active_stage = 1
        badge_text = "阶段一：缩量与离散稳态期"
        macro_upgraded = False

    stage_defs = [
        (1, "STAGE 01", "缩量与离散稳态期"),
        (2, "STAGE 02", "拥挤见顶与先遣撤退期"),
        (3, "STAGE 03", "负反馈翻转与 Vanna 踩踏加速期"),
        (4, "STAGE 04", "极端出清与反向 Vanna 修复期"),
    ]
    cards = []
    for num, code, name in stage_defs:
        if num < active_stage:
            st, st_label = "passed", "已演进"
        elif num == active_stage:
            st, st_label = "active", "当前激活"
        else:
            st, st_label = "watching", "观察中"
        cards.append({"stage": num, "code": code, "name": name, "status": st, "status_label": st_label})

    feedback_chain = [
        {
            "step": 1,
            "name": "相关性抬升",
            "state": "danger" if m["vixeq_vix"] < 1.80 else ("warning" if m["vixeq_vix"] < 2.00 else "normal"),
        },
        {
            "step": 2,
            "name": "离散交易降杠杆平仓",
            "state": "danger" if (m["vixeq_vix"] < 1.70 and m["dspx"] >= 35.0) else ("warning" if m["vixeq_vix"] < 2.00 else "normal"),
        },
        {
            "step": 3,
            "name": "机械买盘消失 & 负Gamma/负Delta顺风",
            "state": "danger" if (m["spx_gex"] < -30.0 and m["net_delta_flow"] < -30.0) else ("warning" if m["spx_gex"] < 0 else "normal"),
        },
        {
            "step": 4,
            "name": "VIX/VVIX跳升 & 期限倒挂",
            "state": "danger" if (m["vvix"] >= 115.0 and m["vix_vxv"] > 1.00) else ("warning" if (m["vvix"] >= 110.0 or m["vix_vxv"] >= 0.98) else "normal"),
        },
        {
            "step": 5,
            "name": "Vanna触发",
            "state": "warning" if (m["vix"] > 28.0 and m["vix_vxv"] > 1.00) else "normal",
        },
        {
            "step": 6,
            "name": "机械式砸盘加速器",
            "state": "danger" if (m["vix"] > 28.0 and m["spx_gex"] < -50.0 and m["net_delta_flow"] < -50.0) else ("warning" if m["net_delta_flow"] < -30.0 else "normal"),
        },
        {
            "step": 7,
            "name": "全市场P/C放量扩散 / OPEX出清",
            "state": "danger" if (m["index_pc"] >= 1.25 or m["total_pc"] >= 1.25 or m["dealer_agg_gamma"] < -8.6) else ("warning" if m["index_pc"] >= 1.10 else "normal"),
        },
    ]

    stage_info = {
        "active_stage": active_stage,
        "is_macro_upgraded": macro_upgraded,
        "badge_text": badge_text,
        "cards": cards,
    }
    return stage_info, feedback_chain


def build_market_snapshot(
    overrides_path: Path, nvda_support_cli: Optional[float] = None
) -> Dict[str, Any]:
    overrides = load_manual_overrides(overrides_path)
    opt_overrides = (
        overrides.get("optional_overrides", {})
        if isinstance(overrides.get("optional_overrides"), dict)
        else {}
    )

    spx_series, spx_src = get_index_with_fallback(["^GSPC", "SPY"])
    vix_series, vix_src = get_index_with_fallback(["^VIX"], cboe_code="VIX")
    if spx_series.empty or vix_series.empty:
        raise RuntimeError("无法获取 ^GSPC 或 ^VIX 基础行情，请检查网络连接。")

    trading_dt = max(spx_series.index[-1], vix_series.index[-1])
    trading_date = trading_dt.strftime("%Y-%m-%d")
    override_date_matched = str(overrides.get("date", "")).strip() == trading_date
    is_monthly_opex = bool(overrides.get("is_monthly_opex", False)) if override_date_matched else False

    nvda_support = float(
        nvda_support_cli
        if nvda_support_cli is not None
        else overrides.get("nvda_support_level", 150.0)
    )

    spx_close = float(spx_series.iloc[-1])
    spx_prev = float(spx_series.iloc[-2]) if len(spx_series) >= 2 else spx_close
    spx_ret_1d_pct = ((spx_close - spx_prev) / max(spx_prev, 1e-6)) * 100.0
    spx_ma20 = float(spx_series.tail(20).mean())
    spx_ma20_dist_pct = ((spx_close - spx_ma20) / max(spx_ma20, 1e-6)) * 100.0

    vix_val = round(float(vix_series.iloc[-1]), 2)
    vix_prev = float(vix_series.iloc[-2]) if len(vix_series) >= 2 else vix_val
    vix_chg_1d_pct = ((vix_val - vix_prev) / max(vix_prev, 1e-6)) * 100.0

    sources: Dict[str, str] = {"spx": spx_src, "vix": vix_src}

    vix9d_s, vix9d_src = get_index_with_fallback(["^VIX9D"], cboe_code="VIX9D")
    if not vix9d_s.empty:
        vix9d_val = round(float(vix9d_s.iloc[-1]), 2)
    else:
        rv5 = float(spx_series.pct_change().dropna().tail(5).std() * math.sqrt(252) * 100.0)
        vix9d_val = round(0.65 * vix_val + 0.35 * rv5, 2)
        vix9d_src = "5D RV 加权替代估算 (模型估算)"
    sources["vix9d"] = vix9d_src

    vix3m_s, vix3m_src = get_index_with_fallback(["^VIX3M", "^VXV"], cboe_code="VIX3M")
    if not vix3m_s.empty:
        vix3m_val = round(float(vix3m_s.iloc[-1]), 2)
    else:
        vix3m_val = round(20.0 + 0.68 * (vix_val - 20.0), 2)
        vix3m_src = "均值回复期限模型 (模型估算)"
    sources["vix3m"] = vix3m_src

    vvix_s, vvix_src = get_index_with_fallback(["^VVIX"], cboe_code="VVIX")
    if not vvix_s.empty:
        vvix_val = round(float(vvix_s.iloc[-1]), 1)
    else:
        vix_vol = float(vix_series.pct_change().dropna().tail(10).std() * math.sqrt(252) * 55.0)
        vvix_val = round(clamp(82.0 + 1.35 * max(0.0, vix_val - 15.0) + vix_vol, 75.0, 175.0), 1)
        vvix_src = "VIX 波动率外推公式 (模型估算)"
    sources["vvix"] = vvix_src

    skew_s, skew_src = get_index_with_fallback(["^SKEW"], cboe_code="SKEW")
    if not skew_s.empty:
        skew_val = round(float(skew_s.iloc[-1]), 1)
    else:
        skew_val = round(clamp(142.0 - 0.8 * spx_ret_1d_pct, 115.0, 175.0), 1)
        skew_src = "偏度经验估算 (模型估算)"
    sources["skew"] = skew_src

    nvda_s, nvda_src = get_index_with_fallback(["NVDA"])
    nvda_val = round(float(nvda_s.iloc[-1]), 2) if not nvda_s.empty else 150.0
    sources["nvda_price"] = nvda_src

    dspx_s, dspx_src = get_index_with_fallback(["^DSPX"], cboe_code="DSPX")
    vixeq_s, vixeq_src = get_index_with_fallback(["^VIXEQ"], cboe_code="VIXEQ")

    if not dspx_s.empty:
        dspx_val = round(float(dspx_s.iloc[-1]), 1)
        sources["dspx"] = dspx_src
        if not vixeq_s.empty:
            vixeq_val = float(vixeq_s.iloc[-1])
            vixeq_vix_val = round(vixeq_val / max(vix_val, 1.0), 2)
            sources["vixeq_vix"] = f"{vixeq_src} / {vix_src}"
        else:
            est_vixeq = 0.97 * math.sqrt((vix_val ** 2) + (dspx_val ** 2))
            vixeq_vix_val = round(est_vixeq / max(vix_val, 1.0), 2)
            sources["vixeq_vix"] = "方差分解恒等式 sqrt(VIX²+DSPX²)/VIX"
    else:
        dspx_val, vixeq_vix_val, est_disp_src = estimate_dspx_and_vixeq(spx_series, vix_val)
        sources["dspx"] = est_disp_src
        sources["vixeq_vix"] = est_disp_src

    eq_pc, tot_pc, idx_pc, pc_src = fetch_cboe_put_call_ratios(trading_date, vix_val)
    sources["equity_pc"] = pc_src
    sources["total_pc"] = pc_src
    sources["index_pc"] = pc_src

    if override_date_matched:
        if opt_overrides.get("dspx") is not None:
            dspx_val = float(opt_overrides["dspx"])
            sources["dspx"] = f"人工修正 ({trading_date})"
        if opt_overrides.get("vixeq_vix") is not None:
            vixeq_vix_val = float(opt_overrides["vixeq_vix"])
            sources["vixeq_vix"] = f"人工修正 ({trading_date})"
        for pc_key in ("equity_pc", "total_pc", "index_pc"):
            if opt_overrides.get(pc_key) is not None:
                if pc_key == "equity_pc":
                    eq_pc = float(opt_overrides[pc_key])
                elif pc_key == "total_pc":
                    tot_pc = float(opt_overrides[pc_key])
                elif pc_key == "index_pc":
                    idx_pc = float(opt_overrides[pc_key])
                sources[pc_key] = f"CBOE 人工修正 ({trading_date})"

    vix_vxv_val = round(vix_val / max(vix3m_val, 1.0), 2)
    vix9d_vix_val = round(vix9d_val / max(vix_val, 1.0), 2)

    reg_dealer = estimate_dealer_metrics_regression(
        spx_ret_1d_pct=spx_ret_1d_pct,
        spx_ma20_dist_pct=spx_ma20_dist_pct,
        vix=vix_val,
        vix_chg_1d_pct=vix_chg_1d_pct,
        vix_vxv=vix_vxv_val,
        vix9d_vix=vix9d_vix_val,
    )
    dealer_vals, dealer_meta = resolve_dealer_exposures(
        trading_date=trading_date,
        overrides=overrides,
        regression_fallback=reg_dealer,
    )
    for k, info in dealer_meta.items():
        sources[k] = info["source"]

    metrics: Dict[str, float] = {
        "vixeq_vix": round(vixeq_vix_val, 2),
        "dspx": round(dspx_val, 1),
        "nvda_price": round(nvda_val, 1),
        "vix": round(vix_val, 1),
        "vix9d": round(vix9d_val, 1),
        "vxv": round(vix3m_val, 1),
        "vix3m": round(vix3m_val, 1),
        "vvix": round(vvix_val, 1),
        "vix_vxv": round(vix_vxv_val, 2),
        "vix9d_vix": round(vix9d_vix_val, 2),
        "skew": round(skew_val, 1),
        "equity_pc": round(eq_pc, 2),
        "total_pc": round(tot_pc, 2),
        "index_pc": round(idx_pc, 2),
        "spx_gex": round(dealer_vals["spx_gex"], 1),
        "dealer_agg_gamma": round(dealer_vals["dealer_agg_gamma"], 1),
        "net_delta_flow": round(dealer_vals["net_delta_flow"], 0),
    }

    metric_statuses = evaluate_metric_statuses(metrics, nvda_support=nvda_support)
    stress_score, stress_breakdown = compute_stress_index(metrics, nvda_support=nvda_support)
    checklist = evaluate_checklist(metrics, is_monthly_opex=is_monthly_opex)
    stage_info, feedback_chain = evaluate_stage_and_chain(
        metrics, stress_score, checklist, is_monthly_opex=is_monthly_opex
    )

    any_dealer_estimated = any(v["is_estimated"] for v in dealer_meta.values())
    term_structure_regime = (
        "Backwardation 倒挂"
        if (metrics["vix_vxv"] > 1.00 or metrics["vix9d_vix"] > 1.00)
        else "Contango 正向"
    )

    payload: Dict[str, Any] = {
        "date": trading_date,
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_benchmark_label": (
            f"{trading_date}（{'月度 OPEX 交割窗口' if is_monthly_opex else '美股最新交易日'}"
            f"{' · 含模型估算项' if any_dealer_estimated else ' · 实盘全量校准'}）"
        ),
        "nvda_support": nvda_support,
        "spx_context": {
            "close": round(spx_close, 2),
            "ret_1d_pct": round(spx_ret_1d_pct, 2),
            "ma20_dist_pct": round(spx_ma20_dist_pct, 2),
            "nvda_support_level": nvda_support,
        },
        "stress_index": stress_score,
        "stress_breakdown": stress_breakdown,
        "active_stage": stage_info["active_stage"],
        "stage": stage_info,
        "feedback_chain": feedback_chain,
        "term_structure": {
            "regime": term_structure_regime,
            "is_backwardation": bool(metrics["vix_vxv"] > 1.00 or metrics["vix9d_vix"] > 1.00),
            "vix9d": metrics["vix9d"],
            "vix": metrics["vix"],
            "vxv": metrics["vxv"],
            "vanna_threshold": 28.0,
        },
        "dealer_estimation_flags": {
            k: {
                "value": metrics[k],
                "is_estimated": dealer_meta[k]["is_estimated"],
                "tag": dealer_meta[k]["tag"],
                "display_text": f"{metrics[k]} {dealer_meta[k]['tag']}".strip(),
                "source": dealer_meta[k]["source"],
            }
            for k in ("spx_gex", "dealer_agg_gamma", "net_delta_flow")
        },
        "dealer_floor_buffer_b": round(metrics["dealer_agg_gamma"] - (-8.6), 1),
        "metrics": metrics,
        "metric_statuses": metric_statuses,
        "checklist": checklist,
        "sources": sources,
        **metrics,
    }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="更新美股期权微观结构与流动性踩踏监控仪表盘数据 (market_data.json)"
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=DEFAULT_OVERRIDES_PATH,
        help="人工补充配置文件路径 (默认: data/manual_overrides.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="输出 JSON 文件路径 (默认: data/market_data.json)",
    )
    parser.add_argument(
        "--nvda-support",
        type=float,
        default=None,
        help="可选覆盖 NVDA 关键上升通道支撑参考位 (默认读取配置文件或 150.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅在终端打印生成的 JSON，不写入磁盘",
    )
    args = parser.parse_args()

    logger.info("开始拉取最新美股期权微观结构指标...")
    snapshot = build_market_snapshot(
        overrides_path=args.overrides,
        nvda_support_cli=args.nvda_support,
    )

    if args.dry_run:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2))
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.output.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)
    tmp_path.replace(args.output)

    logger.info(
        "更新完成 -> %s | 交易日: %s | 综合压力指数: %d/100 | %s",
        args.output,
        snapshot["date"],
        snapshot["stress_index"],
        snapshot["stage"]["badge_text"],
    )
    for k, item in snapshot["dealer_estimation_flags"].items():
        logger.info("做市商指标 %-18s = %-18s [%s]", k, item["display_text"], item["source"])


if __name__ == "__main__":
    main()
