# XAUUSD scalping backtester

A research harness that measures four gold scalping rule sets on real bar data and
tells you, in plain numbers, whether any of them is worth automating.

It reads a CSV. That is all it does with the outside world. There is no broker
connection, no login, no API key, and no code that can place an order. It cannot
lose you money. Its only job is to stop you from building a bot around a strategy
that never worked.

---

## Quick start

```bash
cd gold-scalper-backtest
python3 run_backtest.py                          # runs on generated sample data
python3 run_backtest.py --data XAUUSD_M5.csv     # runs on your MT5 export
```

The first command works immediately, with no data and no setup. It generates a
fake price series so you can see the whole thing run. Every number it prints in
that mode is a property of a random number generator and the report says so at the
top, in the middle, and at the bottom. Do not read anything into it.

Requirements: Python 3.9+ with `pandas` and `numpy`. Nothing else.

```bash
pip install -r requirements.txt
```

---

## Step 1: export XAUUSD M5 from MT5

You need the **desktop** MT5 terminal for this. The mobile app cannot export bars.

1. **Raise the history limit first.** `Tools -> Options -> Charts -> "Max. bars in
   chart"`, set it high (500000 or Unlimited), click OK, and restart MT5. If you
   skip this, MT5 will hand you a short history and you will not notice.

2. **Open the symbol dialog.** In the **Market Watch** window, right click, then
   **Symbols**.

3. **Go to the Bars tab.** Select **XAUUSD**, set the timeframe to **M5**, and set
   the From and To dates. Ask for as much history as your broker has. Six months
   of M5 is about 35,000 bars, which is a reasonable first sample.

4. **Click Request.** The rows appear in the dialog. Check that the last timestamp
   is roughly where you expect it to be. If the list is empty, your broker has not
   downloaded that period yet; request a shorter range.

5. **Click Export** (Export Bars) and save the file. Name it something you will
   recognise later, for example `XAUUSD_M5_2026.csv`.

Official reference for this dialog:
<https://www.metatrader5.com/en/terminal/help/trading/market_watch> (section
"Downloading price history").

MT5 stores everything as one-minute bars and builds other timeframes from them, so
the timeframe you pick in that dialog decides what gets written to the file.

### What the file looks like

Tab separated, with a header, dates as `YYYY.MM.DD`:

```
<DATE>      <TIME>      <OPEN>    <HIGH>    <LOW>     <CLOSE>   <TICKVOL>  <VOL>  <SPREAD>
2026.01.05  00:00:00    4001.24   4002.10   4000.85   4001.92   118        0      22
2026.01.05  00:05:00    4001.92   4003.40   4001.60   4003.10   143        0      21
```

You do not need to convert it. The loader handles the MT5 layout, a plain
`timestamp,open,high,low,close,volume` CSV, tab or comma or semicolon separators,
and decimal commas from a European Windows locale.

The `<SPREAD>` column is the spread in points at each bar. Use it. See step 3.

---

## Step 2: set the server time zone, or the session rules are in the wrong place

MT5 timestamps are the **broker's server clock**, not UTC. This engine needs UTC to
know where London and New York are.

Most brokers run on a fixed `UTC+2` or `UTC+3`. The default here is `+2`:

```bash
python3 run_backtest.py --data XAUUSD_M5.csv --server-tz +2
```

**How to check yours in ten seconds:** look at the timestamp of the most recent bar
in your export and compare it with the current UTC time (or with your own clock in
Beirut, which is UTC+2 in winter and UTC+3 in summer). The gap is your server
offset.

If your broker follows European summer time, give it the zone name instead of a
number and it will handle the switch:

```bash
--server-tz Europe/Athens
```

Getting this wrong by one hour does not affect the trend strategy much. It does
move strategy 4's London and overlap windows, so its results would be measured
against the wrong part of the day.

---

## Step 3: set the costs to your broker's real numbers

Gold scalping is decided by costs. A rule set that looks fine at zero spread is
often negative at a realistic one, and this engine shows you both side by side so
you can see exactly where the edge goes.

| Flag | Default | What it is |
|---|---|---|
| `--spread` | `0.25` | full spread in price units (0.25 = 25 cents = 25 points) |
| `--spread-from-file` | off | use the `<SPREAD>` column of each bar instead of one number |
| `--slippage` | `0.03` | adverse move per side, in price units |
| `--commission-per-lot` | `7.0` | USD per round turn per 1.0 lot |
| `--contract-size` | `100` | ounces per lot |

`--spread-from-file` is the better choice when you have it: it uses the spread your
broker actually quoted on each bar, including the widening at the daily rollover.

Find your real numbers in MT5: right click the symbol -> Specification (spread and
contract size), and your account statement or broker page for commission.

---

## Step 4: run it

```bash
python3 run_backtest.py \
  --data XAUUSD_M5.csv \
  --server-tz +2 \
  --spread-from-file \
  --slippage 0.03 \
  --commission-per-lot 7 \
  --balance 1000 \
  --risk-pct 0.5 \
  --out results/
```

That writes:

- `results/report.md`: the full report, readable
- `results/report.json`: the same numbers, machine readable
- `results/trades_<strategy>.csv`: every trade the engine took, with entry, exit, stop, target, R and exit reason

Other useful flags:

| Flag | Default | What it does |
|---|---|---|
| `--m1 PATH` | none | M1 file for the strategy 3 trigger (see below) |
| `--is-frac` | `0.7` | share of the sample used for choosing parameters |
| `--folds` | `4` | anchored walk-forward folds, `0` to skip |
| `--min-trades` | `30` | below this a statistic is not treated as meaningful |
| `--no-tune` | off | use the specified defaults only, no parameter search |
| `--intrabar` | `pessimistic` | when a bar holds both stop and target, assume the stop |
| `--lot-step` | `0` | set to `0.01` to size positions like a real account |
| `--json` | off | print JSON instead of the text report |
| `--write-sample PATH` | none | write a small MT5-format file so you can see the layout |

---

## The four rule sets

Each one is implemented exactly as it was written down, with its parameters
exposed. Strategy 4 is strategy 1 with a clock attached.

**1. Trend + pullback** (`trend_pullback`)
EMA 50 on M5 sets direction: longs only above it, shorts only below it. RSI 14 has
to dip to 40 or lower and then turn up for a long (60 or higher and turn down for a
short). Stop goes beyond the recent swing plus a small ATR buffer. Target is 1.3R.
Tunable: `rsi_pull` 35/40/45, `rr` 1.2/1.5, `swing` 5/12.

**2. Asian range sweep** (`asian_sweep`)
Marks the Asian session high and low (00:00 to 07:00 UTC). Then waits for price to
sweep one side and close back inside, and enters on that reclaim, stop beyond the
sweep extreme. One trade per side per day at most, and only when the range is at
least one ATR wide. Tunable: `rr` 1.2/1.5/2.0, `buffer_atr`, `min_range_atr`.

**3. VWAP/EMA bias with a fast trigger** (`vwap_bias`)
Session VWAP and EMA 20 give the bias. A fast EMA cross gives the entry. ATR 14
sizes the stop, target 1.5R. Skips entries that are already stretched more than 3
ATR from VWAP.

This is the one rule that asks for **M1** data for the trigger. Without an M1 file
the trigger runs on M5, which is a different rule, and the report says so at the
top. To give it M1 data, export a second file the same way with the timeframe set
to M1 and pass `--m1 XAUUSD_M1.csv`. The bias stays on M5 and the stop is still
sized from M5 ATR, so one-minute noise does not shrink the stop to nothing.

**4. Trend + pullback, London and overlap only** (`trend_pullback_sessions`)
Strategy 1, with entries allowed only 07:00-10:00 and 12:30-15:30 UTC, and the
position closed at the 16:00 UTC bar. Everything else is identical, which is the
point: the difference between its results and strategy 1's is the value of the
session filter.

---

## What the numbers mean

Read this once and the report stops being cryptic.

**trades**: how many times the rule fired. This is the first number to look at.
Under 30 and nothing else on the row means anything. Under 100 and it is still
noise-prone. A strategy with 12 trades and a great profit factor has told you
nothing except that it got lucky twelve times.

**win%**: how often a trade made money. A rule with a 1.5R target wins well under
half the time by design. Do not read win rate as quality. A 30% win rate at 2R is
excellent. A 90% win rate can still lose money if the losers are bigger.

**PF (profit factor)**: dollars won divided by dollars lost. 1.0 is exactly break
even. 1.3 means you won 1.30 for every 1.00 you lost. Below 1.0 means the rule
loses money. This is the number people quote first, and it is the one most easily
inflated by a small sample.

**avg R**: the average result per trade measured in risk units. If you risk $10 a
trade and average `+0.15 R`, you make $1.50 a trade on average. This is the number
that decides whether a bot is worth building, because it does not care how big your
account is. `+0.05 R` over 400 trades is a real edge. `+0.4 R` over 20 trades is a
coincidence.

**net R**: total, in the same units. 40 R means you made forty times your
per-trade risk over the whole sample.

**maxDD%**: the worst peak-to-trough drop in the account, in percent. This is the
number that decides whether you can actually sit through it. If a rule makes 20R a
year with a 15R drawdown, you will quit during the drawdown.

**maxDD R**: the same drawdown measured in risk units, so you can compare rules
regardless of account size.

**lose strk (longest losing streak)**: the longest run of consecutive losers. Expect
it. A rule with a 40% win rate will produce runs of 8 losers in a few hundred
trades, and most people abandon a system during one.

**in-sample vs out-of-sample**: the sample is split by time. Parameters are chosen
on the first 70% only. The last 30% is then run once, with those parameters frozen.
The out-of-sample number is the only one that resembles an honest forecast, and it
is usually worse than the in-sample number. When it is much worse, the rule was
fitted to the past rather than finding something real.

**walk-forward**: the same idea repeated over anchored folds. Train on everything up
to a point, test on the next block, roll forward, stitch the test blocks together.
The stitched result is the closest thing here to "what would this have done if I had
been running it live".

**"costs take X% of the gross edge"**: how much of the profit vanishes when spread,
slippage and commission are charged. Over 100% means the raw edge existed and the
costs ate all of it. That is the normal outcome for gold scalping, and it is the
single most useful line in the report.

---

## How to tell whether a result is real

A result is worth acting on only if all of these hold:

- [ ] the data is real, from your broker, and the report does not say SYNTHETIC
- [ ] at least 100 trades in the full sample
- [ ] positive average R **after** realistic costs
- [ ] positive out-of-sample average R, over at least 30 unseen trades
- [ ] no single walk-forward fold carrying all the profit
- [ ] `--server-tz` set correctly, so session rules are where they belong
- [ ] spread and commission set to your broker's actual figures
- [ ] the same rule set still positive on a second, non-overlapping export (a
      different six months, or a different broker's feed)

Anything short of that is a reason to keep researching, not a reason to fund an
account. And passing all of it is still only a reason to forward-test on a demo
account, because a demo account is the first place where you find out what your
fills actually cost.

---

## Limits of this engine

These are real and they are not going away:

- **OHLC bars do not record order.** When one M5 bar contains both the stop and the
  target, the engine assumes the stop was hit first. That is the pessimistic
  reading, but the truth needs tick data. On scalping timeframes this assumption
  moves results more than anything else in the model.
- **Fills are modelled, not simulated.** Every signal fills at the next bar's open
  plus a fixed cost. Real fills at news, at the daily rollover and in thin hours are
  worse.
- **Spread is constant unless you use `--spread-from-file`.** Broker widening around
  news is not represented unless it is already in your export.
- **No swap, no financing, no margin call.** Trades are capped at one trading day.
- **Tuning is a search.** Picking the best of a small parameter grid on the
  in-sample half is still a selection, so the in-sample number is optimistic by
  construction. That is exactly why the out-of-sample half exists.
- **One broker's prices.** A different feed, spread or fill quality changes the
  numbers. A rule that only works on one broker's data is not a rule.
- **No news filter, no volatility filter, no correlation to DXY or yields.** None
  of that is modelled.

---

## Project layout

```
gold-scalper-backtest/
  run_backtest.py            command line entry point
  requirements.txt
  goldbacktest/
    data.py                  MT5 and plain CSV loading, time zones, validation, synthetic sample
    indicators.py            EMA, RSI, ATR, session VWAP. Causal only.
    costs.py                 spread, slippage, commission
    engine.py                bar by bar simulation, fills, sizing, exits
    metrics.py               profit factor, expectancy, drawdown, streaks
    walkforward.py           in-sample tuning, out-of-sample testing, anchored folds
    report.py                tables, plain language readout, JSON
    strategies/
      trend_pullback.py      strategy 1 and strategy 4
      asian_sweep.py         strategy 2
      vwap_bias.py           strategy 3
  tests/run_tests.py         28 checks on the parts that decide whether a result is real
  example_output_synthetic/  one sample run on generated data, so you can see the output shape
  sample_data/               a small MT5-format file, so you can see the input shape
```

`example_output_synthetic/` contains a full report and trade list produced from the
generated sample. It exists to show you what the output looks like. Its numbers are
fake and the report says so.

Run the checks any time you change the engine:

```bash
python3 tests/run_tests.py
```

They cover the mechanics that quietly break backtests: entry on the next bar only,
stop-first when a bar holds both, gap fills, spread paid on the correct side, sizing
that risks what it says it risks, and a check that no strategy's signals change when
future bars are cut off.

---

## What this means for the trading app

The app you described takes an MT5 login, analyses with AI, and opens and closes
trades. Two things about that, in order:

**This engine is the part that decides whether the rest is worth building.** If none
of these four rule sets survives costs out of sample, an AI layer on top of them
would be automating a losing system faster. Get a rule set that clears the checklist
above first.

**On the login.** An MT5 master password can move money. It never belongs in a chat
message, a database, or an app's config file. Two things to know:

- MT5 has a separate **investor password** that can log in read-only and cannot
  trade. If anything only needs to read your account, that is the password to give
  it.
- Automated execution needs the MT5 terminal running on **Windows**, either an
  Expert Advisor in MQL5 or a Python process attached to the terminal. Nothing can
  place MT5 trades from a phone app.

Nothing in this project needs either password, which is why it can be built and
trusted before any of that is decided.
