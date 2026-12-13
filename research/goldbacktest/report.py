"""Rendering: a console report, a markdown file, and the plain-language readout.

Every judgement in the readout is derived from the numbers on the page. Nothing
is written to sound encouraging.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .metrics import MIN_TRADES_FOR_VERDICT, Metrics


# --------------------------------------------------------------------------- #
# small formatting helpers
# --------------------------------------------------------------------------- #

def num(value, digits: int = 2, dash: str = "n/a") -> str:
    if value is None:
        return dash
    try:
        v = float(value)
    except (TypeError, ValueError):
        return dash
    if math.isnan(v) or math.isinf(v):
        return dash
    return f"{v:.{digits}f}"


def table(headers, rows, aligns=None, max_width=118) -> str:
    rows = [[("" if c is None else str(c)) for c in r] for r in rows]
    ncol = len(headers)
    widths = [len(h) for h in headers]
    for r in rows:
        for i in range(ncol):
            widths[i] = max(widths[i], len(r[i]) if i < len(r) else 0)
    total = sum(widths) + 2 * (ncol - 1)
    while total > max_width and max(widths) > 8:
        i = widths.index(max(widths))
        widths[i] -= 1
        total -= 1
    aligns = aligns or ["<"] * ncol

    def fmt(cells):
        out = []
        for i, c in enumerate(cells):
            if len(c) > widths[i]:
                c = c[: widths[i] - 1] + "~"
            out.append(f"{c:{aligns[i]}{widths[i]}}")
        return "  ".join(out).rstrip()

    lines = [fmt(headers), "-" * min(total, max_width)]
    lines.extend(fmt(r) for r in rows)
    return "\n".join(lines)


def md_table(headers, rows, aligns=None) -> str:
    aligns = aligns or ["---"] * len(headers)
    sep = []
    for a in aligns:
        sep.append("---:" if a == "r" else ":---" if a == "l" else "---")
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    for r in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# report context
# --------------------------------------------------------------------------- #

@dataclass
class ReportContext:
    source: str
    data_desc: str
    synthetic: bool
    server_tz_note: str
    point: float
    data_notes: list = field(default_factory=list)
    cost_models: list = field(default_factory=list)
    sim_cfg: object = None
    intrabar: str = "pessimistic"
    split_desc: str = ""
    folds_desc: str = ""
    min_trades: int = MIN_TRADES_FOR_VERDICT
    strategy_reports: list = field(default_factory=list)
    caveats: list = field(default_factory=list)
    generated_at: str = ""
    m1_used: bool = False
    m1_desc: str = ""
    max_bars: int = 288


BANNER_SYNTHETIC = (
    "SYNTHETIC DATA - these numbers were produced from a random number generator.\n"
    "They are a test of the engine, not a result about gold. Do not act on them."
)


def _row_for(m: Metrics, label: str, cost_label: str) -> list:
    return [
        label,
        cost_label,
        m.trades,
        num(m.win_rate, 1),
        num(m.profit_factor, 2),
        num(m.avg_r, 3),
        num(m.net_r, 1),
        num(m.max_dd_pct, 1),
        num(m.max_dd_r, 1),
        m.longest_loss_streak,
    ]


HEADERS = ["strategy", "costs", "trades", "win%", "PF", "avg R", "net R", "maxDD%", "maxDD R", "lose strk"]
ALIGNS = ["<", "<", ">", ">", ">", ">", ">", ">", ">", ">"]


def _full_sample_rows(ctx: ReportContext) -> list:
    rows = []
    for sr in ctx.strategy_reports:
        for cost in ctx.cost_models:
            m = sr["full"].get(cost.name)
            if m is None:
                continue
            rows.append(_row_for(m, sr["name"], cost.name))
    return rows


def _wf_rows(ctx: ReportContext) -> list:
    rows = []
    for sr in ctx.strategy_reports:
        for f in sr["wf"]["folds"]:
            m = f["metrics"]
            rows.append(
                [
                    sr["name"],
                    f["label"],
                    f"{f['test'][0]:%m-%d} to {f['test'][1]:%m-%d}",
                    m.trades,
                    num(m.avg_r, 3),
                    num(m.profit_factor, 2),
                    num(m.max_dd_r, 1),
                ]
            )
    return rows


def searched_params(t: dict) -> str:
    """Only the knobs the search actually moved, so the row stays readable."""
    keys = t.get("grid_keys") or []
    p = t["params"]
    if keys:
        return ", ".join(f"{k}={p[k]}" for k in keys if k in p)
    if not p:
        return "live settings"
    return "live settings (no search)"


def _tuning_rows(ctx: ReportContext) -> list:
    rows = []
    for sr in ctx.strategy_reports:
        t = sr["tuned"]
        pstr = searched_params(t)
        rows.append(
            [
                sr["name"],
                pstr,
                "default" if t["used_default"] else "tuned",
                num(t["is"].avg_r, 3),
                num(t["oos"].avg_r, 3),
                t["oos"].trades,
            ]
        )
    return rows


# --------------------------------------------------------------------------- #
# plain language
# --------------------------------------------------------------------------- #

def verdict_lines(sr: dict, ctx: ReportContext) -> list:
    """Sentences a non-quant can act on, derived from the metrics."""
    out = []
    real_name = ctx.cost_models[-1].name
    m_real = sr["full"].get(real_name)
    m_none = sr["full"].get(ctx.cost_models[0].name)
    if m_real is None:
        return ["no result produced"]

    oos = sr["tuned"]["oos"]
    name = sr["name"]

    if m_real.trades == 0:
        return [f"{name}: no trades were generated on this data at all."]

    gross = m_none.avg_r if m_none else float("nan")
    net = m_real.avg_r
    line = (
        f"{name}: {m_real.trades} trades. Without costs {num(gross, 3)} R per trade, "
        f"with realistic costs {num(net, 3)} R per trade"
    )
    if m_none and m_none.avg_r and m_none.avg_r > 0 and net < m_none.avg_r:
        share = 100.0 * (m_none.avg_r - net) / m_none.avg_r
        line += f"; costs take {share:.0f}% of the gross edge"
    line += "."
    out.append(line)

    out.append(
        f"  win rate {num(m_real.win_rate, 1)}%, profit factor {num(m_real.profit_factor, 2)}, "
        f"worst drawdown {num(m_real.max_dd_pct, 1)}% of the account "
        f"({num(m_real.max_dd_r, 1)} R), longest losing run {m_real.longest_loss_streak}."
    )

    if net <= 0:
        out.append(
            "  Verdict: loses money after costs as written. Not worth automating."
        )
    elif m_real.trades < MIN_TRADES_FOR_VERDICT:
        out.append(
            f"  Verdict: positive after costs but only {m_real.trades} trades. "
            f"Below {MIN_TRADES_FOR_VERDICT} trades this is not evidence of anything."
        )
    elif oos.trades >= MIN_TRADES_FOR_VERDICT and oos.avg_r <= 0:
        out.append(
            f"  Verdict: the profit does not survive out of sample "
            f"({num(oos.avg_r, 3)} R per trade on {oos.trades} unseen trades). "
            f"The in-sample number is the curve fit, not the edge."
        )
    elif oos.trades >= MIN_TRADES_FOR_VERDICT and oos.avg_r > 0:
        out.append(
            f"  Verdict: positive after costs in both halves "
            f"({num(oos.avg_r, 3)} R per trade out of sample on {oos.trades} trades). "
            f"Promising, not proven: one sample, one broker's spreads, one set of costs."
        )
    else:
        out.append(
            f"  Verdict: positive after costs in-sample, but the out-of-sample half has only "
            f"{oos.trades} trades, so the repeat is untested."
        )
    return out


def overall_conclusion(ctx: ReportContext) -> list:
    if ctx.synthetic:
        return [
            "No conclusion is available. The data is synthetic, so every number above "
            "describes the random generator. Re-run with a real XAUUSD export."
        ]
    real_name = ctx.cost_models[-1].name
    survivors = []
    unconfirmed = []
    for sr in ctx.strategy_reports:
        m = sr["full"].get(real_name)
        oos = sr["tuned"]["oos"]
        ins = sr["tuned"]["is"]
        if not m or m.avg_r <= 0 or m.trades < MIN_TRADES_FOR_VERDICT:
            continue
        if oos.avg_r > 0 and oos.trades >= MIN_TRADES_FOR_VERDICT:
            if ins.avg_r > 0 and ins.trades >= MIN_TRADES_FOR_VERDICT:
                survivors.append(sr["name"])
            else:
                unconfirmed.append("%s (only %d trades in the first half)" %
                                   (sr["name"], ins.trades))
    extra = []
    if unconfirmed:
        extra.append(
            "Positive after costs out-of-sample but not confirmed in the first half: "
            + "; ".join(unconfirmed) + ". Those trades exist only in part of the sample, "
            "so treat them as unproven, not as an edge."
        )
    if survivors:
        return [
            "Rules that stayed positive after costs in both the in-sample and the "
            "out-of-sample half: " + ", ".join(survivors) + ".",
            "That is a reason to forward-test on a demo account, not a reason to fund an "
            "account. Forward testing is the only test with real fills.",
        ] + extra
    return [
        "None of these four rule sets stayed positive after realistic costs across both "
        "halves of the sample.",
        "That is the useful answer: automating any of them as written would lose money. "
        "The next step is changing the rules or the costs, not writing the trade executor.",
    ] + extra


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #

def render_text(ctx: ReportContext) -> str:
    L = []
    bar = "=" * 78
    L.append(bar)
    L.append("XAUUSD SCALPING BACKTEST   research only: no broker, no orders, no credentials")
    L.append(bar)
    if ctx.synthetic:
        L.append("")
        L.append("!! " + BANNER_SYNTHETIC.replace("\n", "\n!! "))
    L.append("")
    L.append("DATA")
    L.append(f"  source            {ctx.source}")
    L.append(f"  bars              {ctx.data_desc}")
    L.append(f"  server timezone   {ctx.server_tz_note} -> converted to UTC")
    L.append(f"  point size        {ctx.point}")
    if ctx.m1_desc:
        L.append(f"  M1 trigger data   {ctx.m1_desc}")
    for n in ctx.data_notes:
        L.append(f"  note              {n}")
    L.append("")
    L.append("COSTS APPLIED")
    for c in ctx.cost_models:
        L.append(f"  {c.name:<30} {c.describe()}")
    cfg = ctx.sim_cfg
    if cfg is not None:
        L.append(
            f"  sizing: risk {cfg.risk_pct}% of equity per trade, "
            f"starting balance ${cfg.balance:,.0f}, max {cfg.max_lots} lots"
        )
    L.append(f"  same-bar stop and target both touched -> assumed {ctx.intrabar}")
    L.append("")
    L.append("RESULTS, FULL SAMPLE (rules exactly as specified, default parameters)")
    L.append(table(HEADERS, _full_sample_rows(ctx), ALIGNS))
    L.append("")
    L.append("WALK-FORWARD")
    L.append(f"  split: {ctx.split_desc}")
    L.append(f"  folds: {ctx.folds_desc}")
    L.append("")
    L.append("  parameters chosen in-sample, result measured out-of-sample")
    L.append(
        table(
            ["strategy", "chosen parameters", "how", "IS avg R", "OOS avg R", "OOS trades"],
            _tuning_rows(ctx),
            ["<", "<", "<", ">", ">", ">"],
        )
    )
    L.append("")
    if any(sr["wf"]["folds"] for sr in ctx.strategy_reports):
        L.append("  out-of-sample pieces, fold by fold (realistic costs)")
        L.append(
            table(
                ["strategy", "fold", "test window", "trades", "avg R", "PF", "maxDD R"],
                _wf_rows(ctx),
                ["<", "<", "<", ">", ">", ">", ">"],
            )
        )
    else:
        L.append("  fold-by-fold results skipped (--folds 0)")
    L.append("")
    L.append("WHAT THE NUMBERS MEAN")
    for sr in ctx.strategy_reports:
        for line in verdict_lines(sr, ctx):
            L.append("  " + line.strip() if not line.startswith("  ") else "    " + line.strip())
    L.append("")
    L.append("BOTTOM LINE")
    for line in overall_conclusion(ctx):
        L.append("  " + line)
    L.append("")
    L.append("LIMITS OF THIS RESULT")
    for c in ctx.caveats:
        L.append(f"  - {c}")
    L.append("")
    L.append(f"generated {ctx.generated_at}")
    return "\n".join(L)


def render_markdown(ctx: ReportContext) -> str:
    L = []
    L.append("# XAUUSD scalping backtest")
    L.append("")
    L.append("*Research only. No broker connection, no credentials, no orders.*")
    L.append("")
    if ctx.synthetic:
        L.append("> **" + BANNER_SYNTHETIC.replace("\n", " ") + "**")
        L.append("")
    L.append("## Data")
    L.append("")
    L.append(f"- Source: `{ctx.source}`")
    L.append(f"- Bars: {ctx.data_desc}")
    L.append(f"- Server timezone: {ctx.server_tz_note}, converted to UTC")
    L.append(f"- Point size: {ctx.point}")
    if ctx.m1_desc:
        L.append(f"- M1 trigger data: {ctx.m1_desc}")
    for n in ctx.data_notes:
        L.append(f"- Note: {n}")
    L.append("")
    L.append("## Costs applied")
    L.append("")
    for c in ctx.cost_models:
        L.append(f"- **{c.name}**: {c.describe()}")
    if ctx.sim_cfg is not None:
        L.append(
            f"- Sizing: risk {ctx.sim_cfg.risk_pct}% of equity per trade, "
            f"starting balance ${ctx.sim_cfg.balance:,.0f}, max {ctx.sim_cfg.max_lots} lots"
        )
    L.append(f"- Same-bar stop and target both touched: assumed **{ctx.intrabar}**")
    L.append("")
    L.append("## Results, full sample")
    L.append("")
    L.append("Rules exactly as specified, with their default parameters.")
    L.append("")
    rows = [
        [sr["name"], c.name, m.trades, num(m.win_rate, 1), num(m.profit_factor, 2),
         num(m.avg_r, 3), num(m.net_r, 1), num(m.max_dd_pct, 1), num(m.max_dd_r, 1),
         m.longest_loss_streak]
        for sr in ctx.strategy_reports
        for c in ctx.cost_models
        for m in [sr["full"].get(c.name)]
        if m is not None
    ]
    L.append(md_table(HEADERS, rows, ALIGNS))
    L.append("")
    L.append("## Walk-forward")
    L.append("")
    L.append(f"Split: {ctx.split_desc}")
    L.append("")
    L.append(f"Folds: {ctx.folds_desc}")
    L.append("")
    L.append("### Parameters chosen in-sample, measured out-of-sample")
    L.append("")
    rows = []
    for sr in ctx.strategy_reports:
        t = sr["tuned"]
        rows.append(
            [
                sr["name"],
                searched_params(t),
                "default" if t["used_default"] else "tuned",
                num(t["is"].avg_r, 3),
                num(t["oos"].avg_r, 3),
                t["oos"].trades,
            ]
        )
    L.append(md_table(["strategy", "chosen parameters", "how", "IS avg R", "OOS avg R", "OOS trades"], rows))
    L.append("")
    L.append("### Fold by fold, realistic costs")
    L.append("")
    if not any(sr["wf"]["folds"] for sr in ctx.strategy_reports):
        L.append("Skipped (--folds 0).")
        L.append("")
        rows = []
    rows = [
        [sr["name"], f["label"], f"{f['test'][0]:%m-%d} to {f['test'][1]:%m-%d}",
         f["metrics"].trades, num(f["metrics"].avg_r, 3), num(f["metrics"].profit_factor, 2),
         num(f["metrics"].max_dd_r, 1)]
        for sr in ctx.strategy_reports
        for f in sr["wf"]["folds"]
    ]
    L.append(md_table(["strategy", "fold", "test window", "trades", "avg R", "PF", "maxDD R"], rows))
    L.append("")
    L.append("## What the numbers mean")
    L.append("")
    for sr in ctx.strategy_reports:
        for line in verdict_lines(sr, ctx):
            L.append(line.strip())
            if not line.startswith("  "):
                L.append("")
        L.append("")
    L.append("## Bottom line")
    L.append("")
    for line in overall_conclusion(ctx):
        L.append(line)
        L.append("")
    L.append("## Limits of this result")
    L.append("")
    for c in ctx.caveats:
        L.append(f"- {c}")
    L.append("")
    L.append(f"*generated {ctx.generated_at}*")
    return "\n".join(L)


def to_json(ctx: ReportContext) -> dict:
    def mj(m: Metrics) -> dict:
        return {
            "trades": m.trades,
            "win_rate_pct": None if m.win_rate != m.win_rate else round(m.win_rate, 2),
            "profit_factor": m.profit_factor,
            "avg_r": None if m.avg_r != m.avg_r else round(m.avg_r, 4),
            "net_r": round(m.net_r, 3),
            "expectancy_usd": None if m.expectancy_usd != m.expectancy_usd else round(m.expectancy_usd, 2),
            "net_usd": round(m.net_usd, 2),
            "max_dd_pct": round(m.max_dd_pct, 2),
            "max_dd_r": round(m.max_dd_r, 2),
            "longest_loss_streak": m.longest_loss_streak,
            "avg_bars_held": None if m.avg_bars_held != m.avg_bars_held else round(m.avg_bars_held, 1),
            "exit_reasons": m.exit_reasons,
            "sample_ok": m.sample_ok,
        }

    return {
        "generated_at": ctx.generated_at,
        "synthetic": ctx.synthetic,
        "data": {
            "source": ctx.source,
            "desc": ctx.data_desc,
            "server_tz": ctx.server_tz_note,
            "point": ctx.point,
            "notes": ctx.data_notes,
            "m1": ctx.m1_desc,
        },
        "costs": [{"name": c.name, "describe": c.describe()} for c in ctx.cost_models],
        "walk_forward": {"split": ctx.split_desc, "folds": ctx.folds_desc},
        "strategies": [
            {
                "key": sr["key"],
                "name": sr["name"],
                "full_sample": {name: mj(m) for name, m in sr["full"].items()},
                "default_params_oos": mj(sr["default"]["oos"]),
                "tuned": {
                    "params": sr["tuned"]["params"],
                    "used_default": sr["tuned"]["used_default"],
                    "reason": sr["tuned"]["reason"],
                    "in_sample": mj(sr["tuned"]["is"]),
                    "out_of_sample": mj(sr["tuned"]["oos"]),
                },
                "walk_forward_stitched": mj(sr["wf"]["metrics"]),
                "walk_forward_folds": [
                    {
                        "fold": f["label"],
                        "test": [str(f["test"][0]), str(f["test"][1])],
                        "params": f["params"],
                        "metrics": mj(f["metrics"]),
                    }
                    for f in sr["wf"]["folds"]
                ],
                "verdict": verdict_lines(sr, ctx),
            }
            for sr in ctx.strategy_reports
        ],
        "conclusion": overall_conclusion(ctx),
        "caveats": ctx.caveats,
    }
