"""Per expiry per minute: ATM, straddle, expected move, PCR, max pain, OI walls, 25-delta skew
and GEX (chain_metrics_1m), from the option metrics of that expiry.

Only minutes with a real trade are in the option metrics, so filler rows' OI of 0 can't
distort PCR, max pain, walls or GEX.
"""

import warnings
from datetime import date

import numpy as np
import pandas as pd


def chain_metrics(underlying: str, expiry: date, df: pd.DataFrame) -> pd.DataFrame:
    meta = df.drop_duplicates("instrument_id").set_index("instrument_id")[["strike", "type"]]
    ce_ids = meta.index[meta["type"] == "CE"]
    pe_ids = meta.index[meta["type"] == "PE"]
    strikes = np.sort(meta["strike"].unique())

    ts_index = pd.DatetimeIndex(sorted(df["ts"].unique()))
    days = ts_index.date
    oi = _pivot(df, "oi", ts_index, meta).ffill().fillna(0)                          # carries over minutes and days
    volume = _pivot(df, "volume", ts_index, meta).fillna(0).groupby(days).cumsum()   # cumulative day volume
    close = _pivot(df, "close", ts_index, meta).groupby(days).ffill()
    iv = _pivot(df, "iv", ts_index, meta).groupby(days).ffill()
    gamma = _pivot(df, "gamma", ts_index, meta).groupby(days).ffill()
    per_ts = df.drop_duplicates("ts").set_index("ts").reindex(ts_index)
    spot, tte = per_ts["spot"], per_ts["time_to_expiry"]

    out = pd.DataFrame(index=ts_index)
    out["spot"] = spot
    out["forward"] = per_ts["forward"]

    with np.errstate(divide="ignore", invalid="ignore"):
        out["pcr_oi"] = oi[pe_ids].sum(axis=1) / oi[ce_ids].sum(axis=1)
        out["pcr_volume"] = volume[pe_ids].sum(axis=1) / volume[ce_ids].sum(axis=1)

    out["call_wall"] = _wall(oi[ce_ids], meta)
    out["put_wall"] = _wall(oi[pe_ids], meta)
    out["max_pain"] = _max_pain(oi, meta, strikes, ce_ids, pe_ids)

    # ATM strike (nearest the forward), IV, straddle
    atm = strikes[np.abs(strikes[None, :] - out["forward"].to_numpy()[:, None]).argmin(axis=1)]
    out["atm_strike"] = atm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN minutes give NaN, as intended
        atm_ivs = [_at_atm(iv[ce_ids], meta, strikes, atm), _at_atm(iv[pe_ids], meta, strikes, atm)]
        out["atm_iv"] = np.nanmean(np.vstack(atm_ivs), axis=0)
    out["straddle"] = _at_atm(close[ce_ids], meta, strikes, atm) + _at_atm(close[pe_ids], meta, strikes, atm)
    out["expected_move"] = spot * out["atm_iv"] * np.sqrt(tte)

    out["skew_25d"] = _skew_25d(df)
    out["net_gex"] = _net_gex(gamma, oi, meta, spot)
    return _finish(out, underlying, expiry)


# One column of df as a ts x instrument_id table, every minute and every contract of the expiry.
def _pivot(df: pd.DataFrame, col: str, ts_index: pd.DatetimeIndex, meta: pd.DataFrame) -> pd.DataFrame:
    return df.pivot(index="ts", columns="instrument_id", values=col).reindex(index=ts_index, columns=meta.index)


# OI wall: the strike with the highest OI on one side (side_oi: that side's OI columns).
def _wall(side_oi: pd.DataFrame, meta: pd.DataFrame) -> pd.Series:
    wall = side_oi.idxmax(axis=1).map(meta["strike"])
    return wall.where(side_oi.sum(axis=1) > 0)


# Max pain: settlement strike that minimises the total payout to option holders.
def _max_pain(oi: pd.DataFrame, meta: pd.DataFrame, strikes: np.ndarray, ce_ids, pe_ids) -> np.ndarray:
    k = strikes.astype(float)
    k_ce = meta.loc[ce_ids, "strike"].to_numpy(float)
    k_pe = meta.loc[pe_ids, "strike"].to_numpy(float)
    payout = (
        oi[ce_ids].to_numpy() @ np.maximum(k[:, None] - k_ce[None, :], 0).T
        + oi[pe_ids].to_numpy() @ np.maximum(k_pe[None, :] - k[:, None], 0).T
    )
    return np.where(oi.sum(axis=1) > 0, strikes[payout.argmin(axis=1)], np.nan)


# Per minute, the value of the ATM strike's contract (frame: one side's columns).
def _at_atm(frame: pd.DataFrame, meta: pd.DataFrame, strikes: np.ndarray, atm: np.ndarray) -> np.ndarray:
    by_strike = frame.rename(columns=meta["strike"]).reindex(columns=strikes)
    cols = np.searchsorted(strikes, atm)
    return by_strike.to_numpy()[np.arange(len(atm)), cols]


# 25-delta skew from contracts that actually traded that minute.
def _skew_25d(df: pd.DataFrame) -> pd.Series:
    traded = df.dropna(subset=["delta", "iv"])
    puts = traded[traded["type"] == "PE"].assign(dist=lambda x: (x["delta"] + 0.25).abs())
    calls = traded[traded["type"] == "CE"].assign(dist=lambda x: (x["delta"] - 0.25).abs())
    put_iv = puts.loc[puts.groupby("ts")["dist"].idxmin()].set_index("ts")["iv"]
    call_iv = calls.loc[calls.groupby("ts")["dist"].idxmin()].set_index("ts")["iv"]
    return put_iv - call_iv


# Net gamma exposure: rupee gamma per 1% move, calls +, puts -.
def _net_gex(gamma: pd.DataFrame, oi: pd.DataFrame, meta: pd.DataFrame, spot: pd.Series) -> pd.Series:
    sign = pd.Series(np.where(meta["type"] == "CE", 1.0, -1.0), index=meta.index)
    gex = (gamma * oi * sign).sum(axis=1, min_count=1)
    return gex * spot * spot * 0.01


# Infinities to null, whole strikes as integers, the underlying and expiry columns in front.
def _finish(out: pd.DataFrame, underlying: str, expiry: date) -> pd.DataFrame:
    out = out.replace([np.inf, -np.inf], np.nan).reset_index(names="ts")
    for col in ["atm_strike", "max_pain", "call_wall", "put_wall"]:
        out[col] = out[col].round().astype("Int64")
    out.insert(0, "underlying", underlying)
    out.insert(1, "expiry", expiry)
    return out.round({"spot": 2, "forward": 2, "straddle": 2, "expected_move": 2})
