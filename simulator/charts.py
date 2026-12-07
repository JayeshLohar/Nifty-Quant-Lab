"""The interactive HTML report (plotly): one self-contained file, opened in the browser.

Overview: capital curve with a marker per trade (click one to open its day), drawdown,
P&L by month and by week, the month / week tables, the cost breakdown (fees and slippage
per month, the slippage setting in the header), and the trade list (each row opens its
day chart).

Day charts, one per day with a trade (drawn when picked, so the page stays fast):
    - spot candles, 1- or 5-minute (buttons), with the strategy's levels as dotted lines,
      its marks (ctx.mark) and bands (ctx.mark_box, e.g. the opening range), the futures
      VWAP moved onto the spot (ctx.vwap_spot) and its bands when CHART_LEVELS names
      "vwap" / "vwap_bands", and BUY (green, up) / SELL (red, down) markers at each fill's
      time, hover: option, price, qty, reason, P&L;
    - the near-month futures volume per bar (1- or 5-minute, with the candles), titled with
      the day's futures coverage;
    - the traded options' premium with the same markers at the fill prices and each
      leg's stop and target;
    - the capital through the day (equity with the open P&L, and closed-trade capital).

Usage:
    from simulator import charts
    charts.write_report(result, path, stats, months, weeks, trades, costs, open_day=None)
"""

import html
import json
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from simulator import candles, indicators

# Reference palette (dataviz skill): blue for capital / gains, red for losses / drawdown,
# green / red for BUY / SELL as on a trading screen, categorical slots in fixed order
BLUE, RED, GREEN, AQUA, VIOLET = "#2a78d6", "#e34948", "#008300", "#1baf7a", "#4a3aa7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

TEMPLATE = Path(__file__).with_name("report_template.html")    # the page; write_report fills its __NAMES__


# IST timestamps without the timezone: plotly.js draws wall-clock times as given.
def _naive(x):
    if isinstance(x, pd.Timestamp):
        return x.tz_localize(None) if x.tzinfo else x
    idx = pd.DatetimeIndex(x)
    return idx.tz_localize(None) if idx.tz is not None else idx


def _layout(fig: go.Figure, height: int):
    fig.update_layout(
        height=height, margin=dict(l=60, r=90, t=50, b=30), paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE, font=dict(family=FONT, size=12, color=INK_2),
        hoverlabel=dict(font=dict(family=FONT)), barcornerradius=4,
        legend=dict(orientation="h", y=1.04, x=0, yanchor="bottom")
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, rangeslider_visible=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickformat=",.0f")


# -- overview -------------------------------------------------------------------------

def overview_figure(result, trades: pd.DataFrame) -> go.Figure:
    eq = result.equity
    close = eq["equity"].groupby(eq.index.date).last()
    days = pd.to_datetime(close.index)
    drawdown = (eq["equity"] - eq["equity"].cummax()).groupby(eq.index.date).min()

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06,
        subplot_titles=("Capital (Rs)", "Drawdown (Rs)")
    )
    fig.add_trace(go.Scatter(
        x=days, y=close.to_numpy(), mode="lines", name="Equity at the close",
        line=dict(color=BLUE, width=2),
        hovertemplate="%{x|%d %b %Y}<br>Rs %{y:,.0f}<extra></extra>"
    ), 1, 1)
    if len(trades):
        text = [
            f"<b>Trade {r.trade}</b> {r.day}<br>{html.escape(r.legs)}<br>{html.escape(r.entry)}"
            f"<br>exit: {html.escape(r.exit)}<br>net Rs {r.net:,.0f} -> capital Rs {r.capital_after:,.0f}"
            for r in trades.itertuples()
        ]
        fig.add_trace(go.Scatter(
            x=_naive(trades["closed"]), y=trades["capital_after"], mode="markers", name="Trade (capital after)",
            marker=dict(
                size=8, color=[BLUE if v > 0 else RED for v in trades["net"]],
                line=dict(width=2, color=SURFACE)
            ),
            text=text, customdata=[str(d) for d in trades["day"]], hovertemplate="%{text}<extra></extra>"
        ), 1, 1)
    fig.add_trace(go.Scatter(
        x=days, y=drawdown.to_numpy(), mode="lines", name="Drawdown", fill="tozeroy",
        line=dict(color=RED, width=2), fillcolor="rgba(227,73,72,0.15)",
        hovertemplate="%{x|%d %b %Y}<br>Rs %{y:,.0f}<extra></extra>"
    ), 2, 1)
    _layout(fig, 560)
    return fig


def periods_figure(months: pd.DataFrame, weeks: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.35, 0.65], horizontal_spacing=0.08,
        subplot_titles=("P&L by month (Rs)", "P&L by week (Rs, week of)")
    )
    for col, table in ((1, months), (2, weeks)):
        fig.add_trace(go.Bar(
            x=table["period"], y=table["P&L"], showlegend=False,
            marker=dict(color=[BLUE if v >= 0 else RED for v in table["P&L"]]),
            customdata=table[["trades", "end capital"]].to_numpy(),
            hovertemplate=(
                "%{x}<br>P&L Rs %{y:,.0f}<br>%{customdata[0]} trades"
                "<br>capital Rs %{customdata[1]:,.0f}<extra></extra>"
            )
        ), 1, col)
    _layout(fig, 340)
    fig.update_xaxes(type="category")
    fig.update_layout(bargap=0.15)
    return fig


# -- day chart ------------------------------------------------------------------------

# Every fill of the day: time, BUY / SELL, price, hover text.
def _fills(legs: list, day: date) -> list[dict]:
    out = []
    for leg in legs:
        if leg.entry_ts.date() == day:
            action = leg.action
            text = (
                f"<b>{action} {leg.label}</b> (open)<br>{leg.entry_ts:%H:%M}  {leg.entry_price:,.2f}"
                f" x {leg.qty}<br>{html.escape(leg.reason)}"
            )
            out.append({
                "ts": leg.entry_ts, "action": action, "price": leg.entry_price, "label": leg.label,
                "text": text
            })
        if leg.exit_ts is not None and leg.exit_ts.date() == day:
            action = "SELL" if leg.side > 0 else "BUY"
            text = (
                f"<b>{action} {leg.label}</b> (close)<br>{leg.exit_ts:%H:%M}  {leg.exit_price:,.2f}"
                f" x {leg.qty}<br>{html.escape(leg.exit_reason)}<br>leg P&L Rs {leg.net:,.0f}"
            )
            out.append({
                "ts": leg.exit_ts, "action": action, "price": leg.exit_price, "label": leg.label,
                "text": text
            })
    return out


# The stop (index 1) or target (2) of a leg as a step line from start to end, or None.
def _steps(leg, index: int, start, end):
    value, xs, ys = None, [], []
    for h in leg.history:
        if h[0] <= start:
            value = h[index]
        elif h[0] <= end:
            xs.append(h[0])
            ys.append(h[index])
    xs, ys = [start, *xs, end], [value, *ys, ys[-1] if ys else value]
    return (xs, ys) if any(y is not None for y in ys) else None


# Per spot minute: the futures VWAP (and bands) moved onto the spot by that minute's basis,
# i.e. what ctx.vwap_spot showed then. Columns vwap, and upper k / lower k for each band.
def _vwap_on_spot(m, day: date, ks: tuple) -> pd.DataFrame | None:
    fut, spot = m.futures(day), m.minutes(day)["close"]
    if fut.empty:
        return None
    basis = fut["close"].reindex(spot.index, method="ffill") - spot
    out = pd.DataFrame(index=spot.index)
    for k in ks or (1.0,):
        bands = indicators.vwap_bands(fut, k).reindex(spot.index, method="ffill")
        out["vwap"] = bands["vwap"] - basis
        out[f"upper {k:g}"], out[f"lower {k:g}"] = bands["upper"] - basis, bands["lower"] - basis
    return out if ks else out[["vwap"]]


def day_figure(result, day: date, rec) -> go.Figure:
    m = result.market
    b1 = m.minutes(day)
    start, end = b1.index[0], b1.index[-1] + pd.Timedelta(minutes=1)
    legs = result.broker.legs_on(day)
    fills = _fills(legs, day)
    fut = m.futures(day)

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, row_heights=[0.50, 0.12, 0.24, 0.14],
        vertical_spacing=0.035,
        subplot_titles=(
            f"{m.underlying} spot", _volume_title(fut, m.futures_coverage(day)), "Option premium", "Capital (Rs)"
        )
    )
    only = _add_spot_and_volume(fig, b1, fut)
    vw = _vwap_on_spot(m, day, rec.vwap) if rec.vwap is not None else None
    if vw is not None:
        _add_vwap(fig, vw)

    # Levels: whole-day dotted lines labelled at the right; marks from the minute they were set
    lines = [(name, y, start) for name, y in rec.levels.items() if y is not None]
    lines += [(label, y, ts) for label, y, ts in rec.marks]
    _add_levels(fig, lines, end)
    _add_boxes(fig, rec.boxes, start, end)
    _add_fill_markers(fig, fills, b1["close"])
    _add_premiums(fig, rec.options, legs, start, end)
    _add_capital(fig, result.equity, start, end)

    fig.update_yaxes(range=_spot_range(b1, lines, vw), row=1, col=1)
    _day_layout(fig, day, fills, legs, only, start, end)
    return fig


def _volume_title(fut: pd.DataFrame, cov: dict) -> str:
    if not len(fut):
        return "Futures volume (no futures data)"
    return (
        f"Futures volume (near month {cov['expiry']}: {cov['minutes']}/{cov['session_minutes']} "
        f"minutes, {cov['volume']:,.0f}{'' if cov['ok'] else ', too thin: futures_ok False'})"
    )


# Spot candles (row 1) and futures volume (row 2), 1- and 5-minute. Returns the indexes of the
# traces drawn only with the 1-minute / the 5-minute button.
def _add_spot_and_volume(fig: go.Figure, b1: pd.DataFrame, fut: pd.DataFrame) -> dict:
    only = {"1-minute": [], "5-minute": []}
    for bars, label, visible in ((b1, "1-minute", True), (candles.resample(b1, 5), "5-minute", False)):
        fig.add_trace(go.Candlestick(
            x=_naive(bars.index), open=bars["open"], high=bars["high"], low=bars["low"],
            close=bars["close"], name=f"Spot {label}", visible=visible,
            increasing=dict(line=dict(color=AQUA, width=1), fillcolor=AQUA),
            decreasing=dict(line=dict(color=RED, width=1), fillcolor=RED)
        ), 1, 1)
        only[label].append(len(fig.data) - 1)
    for bars, label, visible in ((fut, "1-minute", True), (candles.resample(fut, 5), "5-minute", False)):
        fig.add_trace(go.Bar(
            x=_naive(bars.index), y=bars["volume"], name=f"Futures volume {label}",
            visible=visible, showlegend=False, opacity=0.7,
            marker=dict(color=[AQUA if c >= o else RED for o, c in zip(bars["open"], bars["close"])]),
            hovertemplate="%{x|%H:%M}  volume %{y:,.0f}<extra></extra>"
        ), 2, 1)
        only[label].append(len(fig.data) - 1)
    return only


# VWAP of the futures, moved onto the spot, and its bands.
def _add_vwap(fig: go.Figure, vw: pd.DataFrame):
    for col in vw.columns:
        band = col != "vwap"
        fig.add_trace(go.Scatter(
            x=_naive(vw.index), y=vw[col], mode="lines", name="VWAP" if not band else col,
            showlegend=not band, legendgroup="vwap",
            line=dict(color=VIOLET, width=1 if band else 2, dash="dash" if band else "solid"),
            hovertemplate=f"{'VWAP' if not band else 'VWAP ' + col} (on spot) %{{y:,.2f}}<extra></extra>"
        ), 1, 1)


# Dotted level lines on the spot from x0 to the close, each labelled at the right.
def _add_levels(fig: go.Figure, lines: list, end):
    for name, y, x0 in lines:
        fig.add_trace(go.Scatter(
            x=_naive([x0, end]), y=[y, y], mode="lines", name=name, showlegend=False,
            line=dict(color=MUTED, width=1, dash="dot"),
            hovertemplate=f"{html.escape(name)} %{{y:,.2f}}<extra></extra>"
        ), 1, 1)
        fig.add_annotation(
            x=_naive(end), y=y, text=html.escape(name), showarrow=False, xanchor="left",
            font=dict(size=10, color=INK_2), row=1, col=1
        )


# The strategy's bands (ctx.mark_box) on the spot, labelled at their top left.
def _add_boxes(fig: go.Figure, boxes: list, start, end):
    for label, low, high, x0, x1 in boxes:
        fig.add_shape(
            type="rect", x0=_naive(x0 or start), x1=_naive(x1 or end), y0=low, y1=high,
            fillcolor="rgba(42,120,214,0.08)", line=dict(color=BLUE, width=1, dash="dot"), row=1, col=1
        )
        fig.add_annotation(
            x=_naive(x0 or start), y=high, text=html.escape(label), showarrow=False, xanchor="left",
            yanchor="bottom", font=dict(size=10, color=INK_2), row=1, col=1
        )


# Fill markers on the spot (at the spot price of the fill minute) and on the premium.
def _add_fill_markers(fig: go.Figure, fills: list[dict], spot_at: pd.Series):
    for action, color, symbol in (("BUY", GREEN, "triangle-up"), ("SELL", RED, "triangle-down")):
        fs = [f for f in fills if f["action"] == action]
        if not fs:
            continue
        marker = dict(color=color, size=13, symbol=symbol, line=dict(width=2, color=SURFACE))
        text = [f["text"] for f in fs]
        common = dict(mode="markers", marker=marker, text=text, hovertemplate="%{text}<extra></extra>")
        fig.add_trace(go.Scatter(
            x=_naive([f["ts"] for f in fs]), name=action, legendgroup=action,
            y=[float(spot_at.asof(f["ts"])) for f in fs], **common
        ), 1, 1)
        fig.add_trace(go.Scatter(
            x=_naive([f["ts"] for f in fs]), name=action, legendgroup=action, showlegend=False,
            y=[f["price"] for f in fs], **common
        ), 3, 1)


# Premium of each traded option, with each leg's stop and target.
def _add_premiums(fig: go.Figure, options: dict, legs: list, start, end):
    colors = {label: SERIES[i % len(SERIES)] for i, label in enumerate(options)}
    for label, series in options.items():
        fig.add_trace(go.Scatter(
            x=_naive(series.index), y=series["close"], mode="lines", name=label,
            line=dict(color=colors[label], width=2),
            hovertemplate=f"{label}<br>%{{x|%H:%M}}  %{{y:,.2f}}<extra></extra>"
        ), 3, 1)
    for leg in legs:
        a = max(leg.entry_ts, start)
        b = min(leg.exit_ts, end) if leg.exit_ts is not None else end
        for index, name, color in ((1, "stop", RED), (2, "target", GREEN)):
            steps = _steps(leg, index, a, b)
            if steps:
                fig.add_trace(go.Scatter(
                    x=_naive(steps[0]), y=steps[1], mode="lines", line_shape="hv",
                    name=f"{leg.label} {name}", showlegend=False,
                    line=dict(color=color, width=1, dash="dash"),
                    hovertemplate=f"{leg.label} {name} %{{y:,.2f}}<extra></extra>"
                ), 3, 1)


# The capital through the day: equity with the open P&L, and closed-trade capital.
def _add_capital(fig: go.Figure, equity: pd.DataFrame, start, end):
    eq = equity[(equity.index >= start) & (equity.index < end)]
    fig.add_trace(go.Scatter(
        x=_naive(eq.index), y=eq["equity"], mode="lines", name="Equity",
        line=dict(color=BLUE, width=2),
        hovertemplate="%{x|%H:%M}  Rs %{y:,.0f}<extra></extra>"
    ), 4, 1)
    fig.add_trace(go.Scatter(
        x=_naive(eq.index), y=eq["capital"], mode="lines", name="Capital (closed trades)",
        line=dict(color=MUTED, width=1, dash="dot"), line_shape="hv",
        hovertemplate="%{x|%H:%M}  Rs %{y:,.0f}<extra></extra>"
    ), 4, 1)


# Spot y-range: the day's prices plus any level (or VWAP band) within a day's range of them.
def _spot_range(b1: pd.DataFrame, lines: list, vw: pd.DataFrame | None) -> list[float]:
    lo, hi = float(b1["low"].min()), float(b1["high"].max())
    near = [y for _, y, _ in lines if lo - (hi - lo) <= y <= hi + (hi - lo)]
    if vw is not None:
        near += [y for y in (vw.min().min(), vw.max().max()) if lo - (hi - lo) <= y <= hi + (hi - lo)]
    lo, hi = min([lo, *near]), max([hi, *near])
    pad = (hi - lo) * 0.05 or 10
    return [lo - pad, hi + pad]


# Axes, the title with the day's P&L, and the 1-minute / 5-minute buttons.
def _day_layout(fig: go.Figure, day: date, fills: list[dict], legs: list, only: dict, start, end):
    day_pnl = sum(leg.net for leg in legs if leg.exit_ts is not None and leg.exit_ts.date() == day)
    _layout(fig, 1000)
    fig.update_xaxes(range=[_naive(start), _naive(end)], tickformat="%H:%M")
    fig.update_yaxes(tickformat="~s", row=2, col=1)
    fig.update_yaxes(tickformat=",.2f", row=3, col=1)
    fig.update_layout(bargap=0.1)
    visible_1m = [i not in only["5-minute"] for i in range(len(fig.data))]
    visible_5m = [i not in only["1-minute"] for i in range(len(fig.data))]
    title = f"{day:%a %d %b %Y}  ·  {len(fills)} fills  ·  closed legs P&L Rs {day_pnl:,.0f}"
    buttons = [
        dict(label="1-minute", method="restyle", args=[{"visible": visible_1m}]),
        dict(label="5-minute", method="restyle", args=[{"visible": visible_5m}]),
    ]
    fig.update_layout(
        title=dict(text=title, font=dict(color=INK, size=15), x=0, y=0.995),
        updatemenus=[dict(
            type="buttons", direction="left", x=1, xanchor="right", y=1.06, yanchor="bottom",
            showactive=True, buttons=buttons
        )]
    )


# -- the page -------------------------------------------------------------------------

# A plain HTML table; money columns formatted with commas, `links` column linking to its day.
def _table(df: pd.DataFrame, money: tuple = (), links: str | None = None) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for r in df.itertuples(index=False):
        cells = []
        for c, v in zip(df.columns, r):
            if c == links:
                cells.append(f'<td><a href="#day={v}" onclick="showDay(\'{v}\', true)">{v}</a></td>')
            elif c in money:
                cls = " class=neg" if isinstance(v, (int, float)) and v < 0 else ""
                cells.append(f"<td{cls} style='text-align:right'>{v:,.0f}</td>")
            elif isinstance(v, pd.Timestamp):
                cells.append(f"<td>{v:%Y-%m-%d %H:%M}</td>")
            else:
                cells.append(f"<td>{html.escape(str(v))}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


# The summary cards at the top of the page.
def _cards(stats: dict) -> str:
    pf = stats["profit factor"]
    cards = [
        ("Capital", f"Rs {stats['start capital']:,.0f} → Rs {stats['end capital']:,.0f}"),
        ("Net P&L", f"Rs {stats['net P&L']:,.0f} ({stats['return %']:+.2f}%)"),
        ("Trades", f"{stats['trades']} · win rate {stats['win rate %']:.1f}%"),
        ("Average win / loss", f"Rs {stats['average win']:,.0f} / Rs {stats['average loss']:,.0f}"),
        ("Profit factor", "–" if pf == float("inf") else f"{pf:.2f}"),
        ("Max drawdown", f"Rs {stats['max drawdown']:,.0f} ({stats['max drawdown %']:.2f}%)"),
        ("Costs paid", f"Rs {stats['costs paid']:,.0f}"),
        ("Slippage paid", f"Rs {stats['slippage paid']:,.0f}"),
        ("Trades closed for a partial fill", str(stats["partial fills"])),
        ("Skipped orders", str(stats["skipped orders"])),
    ]
    return "".join(
        f"<div class=card><div class=k>{k}</div><div class=v>{html.escape(v)}</div></div>"
        for k, v in cards
    )


def _script_json(s: str) -> str:
    return s.replace("</", "<\\/")


def write_report(
    result, path: Path, stats: dict, months: pd.DataFrame, weeks: pd.DataFrame,
    trades: pd.DataFrame, costs: pd.DataFrame, open_day: date | None = None
):
    r = result
    params = ", ".join(f"{k}={v}" for k, v in r.params.items())
    sizing = f"fixed, {r.lots} lot(s)" if r.sizing == "fixed" else "sized from capital"
    slippage = r.broker.costs.slippage_label(r.underlying)
    costs_view = costs.assign(**{"% of gross": [("–" if pd.isna(v) else f"{v:.1f}%") for v in costs["% of gross"]]})
    money = [c for c in costs.columns if c not in ("period", "trades", "% of gross")]

    trade_cols = ["trade", "day", "opened", "closed", "legs", "lots", "entry", "exit", "net", "capital_after"]
    day_figures = [f'"{d.isoformat()}":{day_figure(r, d, rec).to_json()}' for d, rec in sorted(r.days.items())]
    days_json = "{" + ",".join(day_figures) + "}"
    first = open_day or (min(r.days) if r.days else None)
    no_trades = "<p>No trades.</p>"
    period_money = ("start capital", "P&L", "end capital")
    if len(trades):
        trades_html = _table(trades[trade_cols], money=("net", "capital_after"), links="day")
    else:
        trades_html = no_trades

    # Placeholder in report_template.html -> its content (filled in this order, the plotly library last)
    content = {
        "__TITLE__": html.escape(f"{r.strategy} {r.underlying} {r.from_day} to {r.to_day}"),
        "__SUBTITLE__": html.escape(f"{len(r.market.days)} trading days · sizing {sizing} · {params}"),
        "__SLIPPAGE__": html.escape(f"slippage: {slippage}"),
        "__COSTS__": _table(costs_view, money=tuple(money)) if len(costs) else no_trades,
        "__CARDS__": _cards(stats),
        "__MONTHS__": _table(months, money=period_money),
        "__WEEKS__": _table(weeks, money=period_money),
        "__TRADES__": trades_html,
        "__NODAYS__": "" if r.days else "<p>No day had a trade.</p>",
        "__OPTIONS__": "".join(f"<option>{d.isoformat()}</option>" for d in sorted(r.days)),
        "__FIRST__": json.dumps(first.isoformat() if first else None),
        "__OVERVIEW__": _script_json(overview_figure(r, trades).to_json()),
        "__PERIODS__": _script_json(periods_figure(months, weeks).to_json()),
        "__DAYS__": _script_json(days_json),
        "__PLOTLYJS__": get_plotlyjs(),
    }
    page = TEMPLATE.read_text(encoding="utf-8")
    for placeholder, value in content.items():
        page = page.replace(placeholder, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")

