"""Run a strategy over past data: every buy / sell on a chart, and the capital through time.

Usage:
    python simulator/simulate.py --list
    python simulator/simulate.py orb --underlying NIFTY --from 2025-01-01 --to 2025-12-31 --capital 100000
    python simulator/simulate.py orb --underlying NIFTY --day 2025-03-05          # one day, opens its chart
    python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --set range_minutes=30 stop_pct=0.4
    python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --sizing fixed --lots 2
    python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --sizing capital
    python simulator/simulate.py orb --from 2025-01-01 --to 2025-03-31 --slippage 2x      # or 1 (points), 0.5%

Prints the summary, the tables by month and week and the cost breakdown, and writes
results/simulator/<strategy>_<underlying>_<from>_<to>/ (+ _slippage-<setting> with --slippage)
with report.html (opened in the browser) and the CSVs (trades, orders, skipped, months,
weeks, costs, capital per minute, summary).
"""

import argparse
import importlib
import webbrowser
from datetime import date
from pathlib import Path

from database import UNDERLYINGS
from simulator import charts, report, runner
from simulator.costs import parse_slippage

ROOT = Path(__file__).resolve().parent.parent
STRATEGIES = ROOT / "strategies"
RESULTS = ROOT / "results" / "simulator"


def list_strategies():
    for path in sorted(STRATEGIES.glob("*.py")):
        if path.name.startswith("_"):
            continue
        module = importlib.import_module(f"strategies.{path.stem}")
        doc = (module.__doc__ or "").strip()
        first_line = doc.splitlines()[0] if doc else ""
        print(f"  {path.stem:<24}{first_line}")


def load(name: str):
    if not (STRATEGIES / f"{name}.py").exists():
        raise SystemExit(f"No strategy {name!r} (python simulator/simulate.py --list)")
    module = importlib.import_module(f"strategies.{name}")
    if not hasattr(module, "on_minute") or not hasattr(module, "PARAMS"):
        raise SystemExit(f"strategies/{name}.py needs PARAMS and on_minute(ctx)")
    return module


# --set key=value overrides, each converted to the type of its default.
def parse_set(pairs: list[str], defaults: dict) -> dict:
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or key not in defaults:
            known = ", ".join(f"{k}={v}" for k, v in defaults.items())
            raise SystemExit(f"--set {pair!r}: parameters are {known}")
        default = defaults[key]
        try:
            if isinstance(default, bool):
                out[key] = value.lower() in ("1", "true", "yes", "on")
            elif isinstance(default, int) and value.lstrip("-").isdigit():
                out[key] = int(value)
            elif isinstance(default, (int, float)):
                out[key] = float(value)
            else:
                out[key] = value
        except ValueError:
            raise SystemExit(f"--set {pair!r}: expected a number") from None
    return out


def results_folder(args) -> Path:
    folder = RESULTS / f"{args.strategy}_{args.underlying}_{args.from_day}_{args.to_day}"
    if args.slippage:
        setting = args.slippage.strip().replace("%", "pct")
        folder = folder.with_name(f"{folder.name}_slippage-{setting}")
    return folder


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("strategy", nargs="?", help="a file in strategies/ (without .py)")
    parser.add_argument("--list", action="store_true", help="list the strategies")
    parser.add_argument("--underlying", default="NIFTY", choices=UNDERLYINGS)
    parser.add_argument("--from", dest="from_day", type=date.fromisoformat)
    parser.add_argument("--to", dest="to_day", type=date.fromisoformat)
    parser.add_argument("--day", type=date.fromisoformat, help="simulate one day and open its chart")
    parser.add_argument("--capital", type=float, default=100_000)
    parser.add_argument(
        "--sizing", default="fixed", choices=["fixed", "capital"],
        help="fixed: the strategy's lots (or --lots); capital: lots sized from capital"
    )
    parser.add_argument("--lots", type=int, help="lots per trade with --sizing fixed (default: the strategy's)")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change strategy parameters")
    parser.add_argument(
        "--slippage",
        help=(
            'per fill: "1" (points), "0.5%%" (of the price) or "2x" (costs.toml '
            'doubled); stop fills keep their extra slippage. Default: costs.toml'
        )
    )
    parser.add_argument("--no-open", action="store_true", help="don't open the report in the browser")
    return parser


# The command line, checked: a strategy and a date range (--day sets both ends), unless --list.
def parse_args():
    parser = _parser()
    args = parser.parse_args()
    if args.list:
        return args
    if not args.strategy:
        parser.error("name a strategy (or --list)")
    if args.day:
        args.from_day = args.to_day = args.day
    if not args.from_day or not args.to_day:
        parser.error("give --from and --to, or --day")
    try:
        parse_slippage(args.slippage)
    except ValueError as e:
        parser.error(str(e))
    return args


# Print the summary, save the CSVs and the HTML report, and open it.
def write_outputs(result, args):
    trades = report.trades_table(result)
    stats = report.summary(result, trades)
    months = report.by_period(result, trades, "M")
    weeks = report.by_period(result, trades, "W")
    costs = report.cost_breakdown(result, trades)
    report.print_summary(result, stats, months, weeks, costs)

    folder = results_folder(args)
    report.save_csv(result, folder, trades, stats, months, weeks, costs)
    page = folder / "report.html"
    charts.write_report(result, page, stats, months, weeks, trades, costs, open_day=args.day)
    print(f"\nReport: {page}")
    if not args.no_open:
        webbrowser.open(page.as_uri() + (f"#day={args.day}" if args.day else ""))


def main():
    args = parse_args()
    if args.list:
        return list_strategies()

    strategy = load(args.strategy)
    params = parse_set(args.set, strategy.PARAMS)
    print(f"Simulating {args.strategy} on {args.underlying}, {args.from_day} to {args.to_day} ...")
    result = runner.run(
        strategy, args.strategy, args.underlying, args.from_day, args.to_day, args.capital,
        sizing=args.sizing, lots=args.lots, params=params, chart_every_day=bool(args.day),
        slippage=args.slippage
    )
    write_outputs(result, args)


if __name__ == "__main__":
    main()
