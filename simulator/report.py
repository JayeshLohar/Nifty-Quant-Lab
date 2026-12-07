"""Terminal summary and CSV tables of a simulation.

Usage:
    from simulator import report
    trades = report.trades_table(result)
    stats = report.summary(result, trades)
    costs = report.cost_breakdown(result, trades)
    report.print_summary(result, stats, report.by_period(result, trades, "M"), costs=costs)
    report.save_csv(result, folder, trades, stats, months, weeks, costs)
"""

from pathlib import Path

import pandas as pd

# Cost breakdown columns: order field (costs.FEES, plus slippage) -> column name
COST_NAMES = {
    "brokerage": "brokerage", "stt": "STT", "exchange": "exchange", "sebi": "SEBI",
    "stamp_duty": "stamp duty", "gst": "GST", "slippage": "slippage"
}


# One row per closed trade.
def trades_table(result) -> pd.DataFrame:
    rows = []
    for t in result.closed_trades:
        filled = [leg for leg in t.legs if leg.status == "closed"]
        rows.append({
            "trade": t.id,
            "day": min(leg.entry_ts for leg in filled).date(),
            "opened": min(leg.entry_ts for leg in filled),
            "closed": t.closed,
            "legs": " + ".join(f"{'BUY' if leg.side > 0 else 'SELL'} {leg.strike} {leg.type}" for leg in filled),
            "lots": t.size * max(leg.lots for leg in filled),
            "entry": filled[0].reason,
            "exit": "; ".join(dict.fromkeys(leg.exit_reason for leg in filled)),
            "gross": round(sum(leg.gross(leg.exit_price) for leg in filled), 2),
            "costs": round(sum(leg.entry_cost + leg.exit_cost for leg in filled), 2),
            "slippage": round(sum(leg.slippage for leg in filled), 2),
            "net": round(t.net, 2),
            "capital_before": round(t.capital_before, 2),
            "capital_after": round(t.capital_after, 2),
            "margin": round(t.margin, 2),
            "notes": "; ".join(t.notes),
        })
    columns = [
        "trade", "day", "opened", "closed", "legs", "lots", "entry", "exit", "gross", "costs", "slippage",
        "net", "capital_before", "capital_after", "margin", "notes"
    ]
    return pd.DataFrame(rows, columns=columns)


def summary(result, trades: pd.DataFrame) -> dict:
    start, end = result.capital, result.broker.capital
    equity = result.equity["equity"]
    peak = equity.cummax()
    drawdown = equity - peak
    wins, losses = trades[trades["net"] > 0], trades[trades["net"] < 0]
    loss_total = -losses["net"].sum()
    return {
        "start capital": start,
        "end capital": end,
        "net P&L": end - start,
        "return %": (end / start - 1) * 100,
        "trades": len(trades),
        "win rate %": len(wins) / len(trades) * 100 if len(trades) else 0.0,
        "average win": wins["net"].mean() if len(wins) else 0.0,
        "average loss": losses["net"].mean() if len(losses) else 0.0,
        "profit factor": wins["net"].sum() / loss_total if loss_total > 0 else float("inf"),
        "max drawdown": drawdown.min(),
        "max drawdown %": (drawdown / peak).min() * 100,
        "costs paid": trades["costs"].sum(),
        "slippage paid": trades["slippage"].sum(),
        "partial fills": sum(1 for t in result.closed_trades if t.partial_fill),
        "skipped orders": len(result.broker.skipped),
    }


# Brokerage, STT, exchange charges, SEBI fee, stamp duty, GST and slippage (Rs) per calendar
# month (by the day each trade closed) and in total, with the gross P&L before slippage and
# costs (at the traded prices) and slippage + costs as a % of it ('-' when it isn't positive).
def cost_breakdown(result, trades: pd.DataFrame) -> pd.DataFrame:
    columns = ["period", "trades", "gross before costs", *COST_NAMES.values(), "slippage + costs", "% of gross"]
    if trades.empty:
        return pd.DataFrame(columns=columns)
    month = {r.trade: r.closed.strftime("%Y-%m") for r in trades.itertuples()}
    fills = pd.DataFrame([o for o in result.broker.orders if o["status"] == "filled" and o["trade"] in month])
    fills["period"] = fills["trade"].map(month)
    t = trades.assign(period=trades["trade"].map(month), before=trades["gross"] + trades["slippage"])
    rows = []
    for period in [*sorted(t["period"].unique()), "total"]:
        sel = t if period == "total" else t[t["period"] == period]
        f = fills if period == "total" else fills[fills["period"] == period]
        row = {"period": period, "trades": len(sel), "gross before costs": round(float(sel["before"].sum()), 2)}
        row.update({name: round(float(f[key].sum()), 2) for key, name in COST_NAMES.items()})
        row["slippage + costs"] = round(sum(row[name] for name in COST_NAMES.values()), 2)
        gross = row["gross before costs"]
        row["% of gross"] = round(row["slippage + costs"] / gross * 100, 1) if gross > 0 else None
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


# Per calendar month ('M') or week ('W', labelled by its Monday): start capital, P&L,
# end capital and trades, by the day each trade closed.
def by_period(result, trades: pd.DataFrame, freq: str) -> pd.DataFrame:
    periods = pd.to_datetime(result.market.days).to_period(freq).unique()
    closed = pd.to_datetime([t.date() for t in trades["closed"]]).to_period(freq)
    capital, rows = result.capital, []
    for p in periods:
        sel = trades[closed == p]
        pnl = float(sel["net"].sum())
        label = str(p) if freq == "M" else p.start_time.date().isoformat()
        rows.append({
            "period": label, "start capital": round(capital, 2), "P&L": round(pnl, 2),
            "end capital": round(capital + pnl, 2), "trades": len(sel)
        })
        capital += pnl
    return pd.DataFrame(rows, columns=["period", "start capital", "P&L", "end capital", "trades"])


def _rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def print_summary(
    result, stats: dict, months: pd.DataFrame, weeks: pd.DataFrame | None = None,
    costs: pd.DataFrame | None = None
):
    r = result
    lots = f", {r.lots} lot(s)" if r.sizing == "fixed" else ""
    print(
        f"\n{r.strategy} on {r.underlying}, {r.from_day} to {r.to_day}  "
        f"({len(r.market.days)} trading days, sizing {r.sizing}{lots})"
    )
    print(f"params: {', '.join(f'{k}={v}' for k, v in r.params.items())}")
    print(f"slippage: {r.broker.costs.slippage_label(r.underlying)}\n")
    for label, value in _stat_lines(stats):
        print(f"  {label:<20}{value}")
    _print_tables(months, weeks, costs)
    if r.broker.skipped:
        print(f"\nSkipped ({len(r.broker.skipped)}, first 10):")
        for s in r.broker.skipped[:10]:
            print(f"  {s['ts']:%Y-%m-%d %H:%M}  {s['what']}: {s['reason']}")


# The summary's (label, value) lines.
def _stat_lines(stats: dict) -> list[tuple[str, str]]:
    pf = stats["profit factor"]
    return [
        ("Capital", f"{_rs(stats['start capital'])} -> {_rs(stats['end capital'])}"),
        ("Net P&L", f"{_rs(stats['net P&L'])}  ({stats['return %']:+.2f}%)"),
        ("Trades", f"{stats['trades']}  (win rate {stats['win rate %']:.1f}%)"),
        ("Average win / loss", f"{_rs(stats['average win'])} / {_rs(stats['average loss'])}"),
        ("Profit factor", "-" if pf == float("inf") else f"{pf:.2f}"),
        ("Max drawdown", f"{_rs(stats['max drawdown'])}  ({stats['max drawdown %']:.2f}%)"),
        ("Costs paid", _rs(stats["costs paid"])),
        ("Slippage paid", _rs(stats["slippage paid"])),
        ("Partial fills", f"{stats['partial fills']} trades closed for a partial fill"),
        ("Skipped orders", str(stats["skipped orders"])),
    ]


# The month / week tables and the cost breakdown, when there are any.
def _print_tables(months: pd.DataFrame, weeks: pd.DataFrame | None, costs: pd.DataFrame | None):
    for title, table in (("By month", months), ("By week", weeks)):
        if table is not None and len(table):
            print(f"\n{title}")
            print(table.to_string(index=False, formatters={
                c: "{:,.0f}".format for c in ("start capital", "P&L", "end capital")
            }))
    if costs is not None and len(costs):
        print("\nCosts (Rs; gross = P&L at the traded prices, before slippage and costs)")
        money = ["gross before costs", *COST_NAMES.values(), "slippage + costs"]
        print(costs.to_string(index=False, formatters={
            **{c: "{:,.0f}".format for c in money},
            "% of gross": lambda v: "-" if pd.isna(v) else f"{v:.1f}%"
        }))


def save_csv(
    result, folder: Path, trades: pd.DataFrame, stats: dict, months: pd.DataFrame, weeks: pd.DataFrame,
    costs: pd.DataFrame
):
    folder.mkdir(parents=True, exist_ok=True)
    costs.to_csv(folder / "costs.csv", index=False)
    trades.to_csv(folder / "trades.csv", index=False)
    pd.DataFrame(result.broker.orders).to_csv(folder / "orders.csv", index=False)
    pd.DataFrame(result.broker.skipped, columns=["ts", "what", "reason"]).to_csv(folder / "skipped.csv", index=False)
    months.to_csv(folder / "months.csv", index=False)
    weeks.to_csv(folder / "weeks.csv", index=False)
    result.equity.to_csv(folder / "capital.csv")
    pd.Series({**stats, "slippage setting": result.broker.costs.slippage_label(result.underlying)}).to_csv(
        folder / "summary.csv", header=["value"])
