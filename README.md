# XAUUSD signals, for your phone

A small robot that wakes up every 5 minutes on GitHub, looks at gold, checks four
scalping setups, and sends you a Telegram message when one of them triggers. You
place the trade yourself in the MT5 app. Nothing here can touch your account.

There are two halves, and they share the same rules:

- **The alert job** (`app/`, `.github/workflows/signals.yml`) runs every 5 minutes.
- **The backtester** (`research/`) measures those same rules on real history. It
  runs only when you tap Run workflow, so it costs nothing and sends nothing.

## What it does

- Pulls XAUUSD 5-minute bars from a free source (Yahoo Finance `GC=F`, no key).
- Evaluates ten rules: the original four plus a prior-day sweep, VWAP mean
  reversion, an Asian breakout retest, a London open reversal, a structure
  continuation and an RSI divergence setup.
- Scores every candidate 0-100 for confluence and only sends the ones above your
  threshold.
- Applies risk filters before anything is sent: reward/risk minimum, a cap on
  signals per day, a cooldown per rule, a stop after 3 losing signals, a daily
  loss limit, and a kill switch.
- Sends one Telegram message per setup with entry, stop, target, suggested size
  and the reason it fired.
- Tracks what happened to each signal afterwards (stop or target) and pauses
  itself when the day goes badly.
- Writes everything to `logs/` so you can audit it later.

## The ten rules, and what the numbers say

Measured on 68 days of 5-minute gold (2026-10-04 to 2026-12-11), spread 0.25,
$7 per lot round turn, 0.5% risk on $1,000, 0.01 lot step, walk-forward split at
70%. Only setups that could actually be sized were counted (see the sizing note
below).

| rule | what it looks for | sized trades | avg R | both halves? |
| --- | --- | --- | --- | --- |
| trend_continuation | higher lows, pullback to EMA20, continuation close | 121 | +0.230 | yes (+0.143 in, +0.698 out) |
| london_reversal | first London impulse fails through the 07:00 open | 22 | +0.280 | yes, but thin |
| asian_break_retest | Asian range break, entry on the retest | 54 | -0.022 | no |
| asian_sweep | sweep of the Asian high/low and reclaim | 59 | -0.276 | no |
| pd_sweep_reclaim | sweep of the prior day's high/low and reclaim | 52 | -0.215 | no |
| m5_bias_m1 | VWAP + EMA20 bias, M1 trigger | 43 | +0.066 | unproven, M1 only 7 days |
| divergence_reversal | RSI divergence at a recent swing, confirmed | 23 | +0.135 | no out-of-sample trades |
| vwap_reversion | fade a stretched move back to VWAP in a range | 6 | +0.193 | too few |
| trend_pullback | EMA50 trend, RSI pullback | 2 | +0.163 | too few |
| session_trend | trend pullback, London hours only | 1 | -1.019 | nothing to say |

Marked as adding trades without adding edge: `asian_sweep`, `pd_sweep_reclaim`
and `asian_break_retest`. They are in the code and in the study, and they are
allowed to fire, but their numbers are negative and the README says so rather
than quietly keeping them.

## The quality score

Every candidate gets 0-100 from seven independent readings: 30-minute trend
agreement (20), distance from VWAP (15), volatility inside its band (10), session
quality (10), clear structure with no opposing level in the way (15), other rules
firing the same way (20), RSI divergence (10). The alert shows the score and the
top three reasons.

It is calibrated on the data, not chosen as a round number. Outcomes by bucket,
same sample:

| score | trades | avg R |
| --- | --- | --- |
| 0-40 | 176 | -0.028 |
| 40-50 | 72 | -0.070 |
| 50-60 | 84 | +0.320 |
| 60-70 | 45 | -0.183 |
| 70-80 | 4 | +0.080 |
| 80-100 | 2 | +1.395 |

Below 50 is negative (-0.040R over 248 trades). At 50 and above it is +0.161R
over 135 trades. But the buckets are **not monotone**: the 50-60 band carries the
gain and the 60-70 band gives some of it back. So the score is a weak separator,
not a clean gradient, and it is shipped as a soft gate at 50, not as a promise.

Calibrated on the in-sample half only, the best threshold that kept at least 30
in-sample trades was 50: in-sample +0.149R over 103 trades, out-of-sample
+0.202R over 32 trades. It held. Thirty-two trades is still thin.

## Safer mode, side by side

This is what `config.json` ships with now.

| | before (no score) | safer mode (score 50+) |
| --- | --- | --- |
| trades in the sample | 383 | 135 |
| trades per month | 171 | 60 |
| expectancy | +0.031R | +0.161R |
| in-sample | +0.023R (285) | +0.149R (103) |
| out-of-sample | +0.054R (98) | +0.202R (32) |

It fires about a third as often and the average trade is five times better in R.
That is the honest version of "safer": fewer trades, better average, and still a
small sample on one futures feed.

## The entry filters, tested one at a time

Same data, same rules, one switch at a time. Baseline was -0.089R over 83 trades
on the original four rules.

| filter | result | verdict |
| --- | --- | --- |
| London + New York only | -0.334R, 52 trades | hurt: the excluded hours were carrying the winners |
| stop after a losing trade | -0.331R, 39 trades | hurt: it cuts the recovery trade |
| one trade per day | -0.069R, 22 trades | slightly better, sample too small |
| volatility band | no change | no effect in this sample |
| spread cap | no effect | **untestable here**: the free feed has no per-bar spread |
| news blackout | not run | **untestable here**: the free calendar only publishes the current week |

So the filters that sound safest were the ones that cost the most. The two that
cannot be measured on free data are in the code, off by default except the spread
guard, which does nothing until a feed carries a spread column.

## The sizing limit nobody mentions

At $1,000 with 0.5% risk you can lose $5 per trade. With a 0.01 lot minimum that
is $1 per dollar of stop, so **any setup whose stop is wider than $5 cannot be
traded at all**. 59% of the 925 candidate setups in this sample were dropped for
exactly that reason. The study counts only the tradeable ones, which is why its
numbers differ from a study that ignores lot size.

Practical meaning: a small account trades fewer, tighter setups. Either accept
that, raise the risk percentage (and the drawdown), or fund the account properly
before judging the system.

## The setup-quality model (an experiment, not in the alert path)

Trained on four years of XAUUSD M5 from the free Dukascopy feed (bid bars,
2023-01 to 2026-11, 344,084 bars), which produced 20,092 candidate setups, 15,565
of them sizeable at $1,000 and 0.5% risk. Each row carries what a trader could
know at the bar's close and the outcome the same engine simulated.

Features: hour and weekday, ATR and its ratio to the 200-bar median, distance to
VWAP and its slope, distance to the prior day's high and low, 30-minute trend
agreement, position inside the 24-bar range, swing distances, RSI and its change,
EMA slope, divergence, bars since the prior-day levels were touched, how many
other rules fired the same way, the stop distance in ATR, and the rule identity.

Model: gradient-boosted trees (HistGradientBoosting, depth 3, 300 iterations with
early stopping). At a few thousand labelled rows of tabular features this beats a
linear model, and a sequence network would need far more data and cost far more
to train for no proven gain.

Validation is the point of the exercise, so it is strict: an expanding window,
out-of-sample blocks of six months, and the decision threshold chosen only on the
last 20% of each training window. Out of sample, all folds pooled:

| system | trades | win % | expectancy R | profit factor | max DD R |
| --- | --- | --- | --- | --- | --- |
| take every candidate | 7,419 | 36.8 | -0.170 | 0.76 | 1,273.8 |
| confluence score >= 50 | 2,743 | 35.7 | -0.182 | 0.76 | 532.4 |
| model at its chosen threshold | 398 | 59.3 | +0.339 | 1.80 | 11.2 |

Every fold was positive for the model (+0.202, +0.481, +0.666, +0.780, +0.778).
AUC by fold 0.58-0.66, Brier 0.22 against a 0.36 base rate. Control run with the
training labels shuffled, same pipeline: -0.113R over 93 trades, which is what the
method produces when there is nothing to learn.

Shadow mode is wired and running quietly. A daily job (`.github/workflows/shadow.yml`,
06:20 UTC) scores the last ten days of candidates with the saved model and writes
`shadow/picks-YYYY-MM-DD.jsonl`, one line per candidate with both verdicts,
`model_would_take` and `score_would_take`, and `sent: false`. It sends nothing and
the alerts stay on the score gate. After a few weeks that file is the comparison:
same bars, two opinions, no money.

What to be sceptical about, plainly: 398 trades over four years is about eight a
month, the last two folds kept only 23 and 13 trades, it is one instrument on one
free feed with no per-bar spread, and a model that selects 5% of setups is the
easiest kind to overfit. It is therefore **not wired into the alerts**. It is a
documented experiment you can rerun: Actions, then Setup-quality model, then Run
workflow. The report lands on the run page and as an artifact.

## What it does not do

- It does not place, modify or close any order. There is no broker connection.
- It does not ask for, store or transmit your MT5 login or password.
- It cannot see your real trades, so its loss tracking counts **signals**, not
  your fills.
- It cannot promise the setups work. See the next section.

## Read this before you turn it on

**The first version lost money, and the current one is only promising.** On 68
days of 5-minute gold with costs, the original four rules did not stay positive
across both halves of the sample. Adding six rules and the quality gate changes
the picture to +0.161R per trade over 135 trades, which is 60 trades a month
instead of 171, and it held out of sample. But that is one futures feed, 68 days,
32 out-of-sample trades at the gate, and the score buckets are not monotone. So:
run the studies yourself, read the numbers, and treat the alerts as information
rather than as a system that makes money.

**A 5-minute cron is not a live feed.** GitHub starts the job every 5 minutes but
often runs it late, by a few minutes and sometimes much more. So:

- prices in the message are from the last **closed** 5-minute bar, not the current
  tick, and can be a dollar or more away by the time you read it;
- a setup that forms and fails between two runs is simply missed;
- two runs can never be closer together than GitHub allows, so this is not
  scalping at tick speed. If you need that, this is the wrong tool.

**The data is gold futures, not your broker's gold.** Yahoo's `GC=F` is the COMEX
futures contract: levels run a few dollars from the spot XAUUSD quote in your MT5
app, its trading hours are futures hours, and its spread is not your broker's. It
answers "does the edge roughly survive costs", not "what will my account do". If
you want spot prices, add a free Twelve Data key as `TWELVEDATA_API_KEY` and set
`"provider": "twelvedata"` in `config.json`.

**Nothing here is financial advice,** and no filter can make a losing rule win.

## Set it up from your phone

You need: a GitHub account, and Telegram. No computer, no Python, no terminal.

1. **Create the repo.** In a phone browser go to github.com, tap **+**, then
   **New repository**. Name it `xauusd-signals`, choose **Public** (public repos
   get unlimited free Actions minutes; private ones have a 2,000 minute monthly
   cap and this job alone would use about 5,000), and create it.
2. **Upload the zip.** In the new repo tap **Add file**, then **Upload files**,
   pick `xauusd-signals.zip` from your phone's Files app, and commit.
3. **Unpack it.** Tap **Add file**, then **Create new file**. In the filename box
   type exactly `.github/workflows/unpack.yml`, paste the contents of
   `PHONE-SETUP-unpack.yml` from this project, and commit. Within a minute the
   project unpacks itself into the repo. Then delete the zip and the helper file
   (open each, tap the bin icon).
4. **Make a Telegram bot.** In Telegram, message **@BotFather**, send `/newbot`,
   pick any name, and copy the token it gives you (looks like `123456:ABC-...`).
5. **Get your chat id.** Message **@userinfobot**. It replies with your numeric
   id. That number is your chat id.
6. **Add both as secrets.** In the repo: **Settings**, then **Secrets and
   variables**, then **Actions**, then **New repository secret**. Add
   `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` with the values from steps 4 and 5.
7. **Test the channel.** Tap **Actions**, pick **XAUUSD signals**, tap **Run
   workflow**, tick `test_message`, and run it. If your phone buzzes, delivery
   works. If not, the run log says which secret is missing.
8. **Set your numbers.** Open `config.json` in the repo, tap the pencil, and set
   `account_equity` to your real balance and `risk_per_trade_pct` to what you are
   willing to lose on one trade. Commit. The job now runs on its own every 5
   minutes.

First run of the day is the interesting one: open **Actions**, tap the newest
run, and read the log. It prints one line per rule saying why it did or did not
fire, e.g. `after 16:00 UTC, no new trades` or `Asian range 4021.10-4048.30 not
swept and reclaimed`.

## When a message arrives

It looks like this:

```
XAUUSD شراء
دخول: 4021.40
ستوب: 4018.10
هدف: 4025.85
R:R = 1.4
الحجم المقترح: 0.02 لوت (مخاطرة ~$5.00)
السبب: ...
الجودة: 62/100 — clear structure (+15); 30m trend (+20); rule agreement (+10)
```

Check the price on your own chart first. If the market has moved past the entry
by more than about a third of the stop distance, skip it: the reward/risk you
were offered no longer exists. Set the stop and target exactly as given. Never
widen a stop after entry.

Set `"language": "en"` in `config.json` if you would rather read the messages in
English.

## Settings that matter (`config.json`)

| setting | what it does |
| --- | --- |
| `account_equity` | used only to size trades; it does not connect to anything |
| `risk_per_trade_pct` | percent of equity risked per signal (0.5 is a sane start) |
| `max_signals_per_day` | hard cap on messages per day |
| `max_open_signals` | how many signals can be live at once |
| `cooldown_minutes` | minimum gap before the same rule can fire again |
| `max_consecutive_losses` | after this many losing signals, the day stops |
| `daily_loss_limit_r` | stop for the day after this much R lost on signals |
| `min_rr` | reject anything with worse reward/risk than this |
| `strategies` | which of the ten rules may fire |
| `scoring.min_score` | quality gate, 0-100; 50 is the calibrated setting |
| `filters.spread_cap` | skip bars whose spread is above its rolling median |
| `filters.session` | restrict entries to 07:00-11:00 and 12:30-16:00 UTC |
| `filters.vol_band` | skip when ATR is far from its 200-bar median |
| `filters.one_per_day` | at most one entry per UTC day |
| `filters.stop_after_loss` | no new entry after a loss that day |
| `filters.news_block` | no entry within 30 minutes of a high-impact USD release |
| `kill_switch` | `true` blocks all new signals; it never closes anything |
| `delivery.dry_run` | `true` prints to the log instead of sending; off by default, and the manual test-message run ignores it unless you pass `--dry-run` |
| `delivery.channel` | `telegram`, `webhook` or `log` |
| `provider` | `yahoo` (default), `twelvedata` (spot, needs a key) or `csv` |

To stop everything for a while, set `"kill_switch": true` and commit.

## Run the studies from your phone

Tap **Actions**, then **Filter and score study**, then **Run workflow**. It
fetches 60 days of gold itself, runs both studies, and writes the tables onto the
run page. Two extra workflows exist for the same reason: **XAUUSD backtest** (the
full report) and **XAUUSD signals** (the alert job).

## Run the backtest from your phone

1. Tap **Actions**, then **XAUUSD backtest**, then **Run workflow**.
2. Leave the defaults, or change `source`, `range`, `spread`, `commission`,
   `balance` and `risk_pct`. Tap **Run workflow**.
3. When it finishes, the report is written straight onto the run page under
   **Summary**, readable on the phone. The same report, plus a CSV of every trade,
   is in the **Artifacts** section at the bottom of the run.

Notes on the inputs: `source: auto` tries Yahoo, then Twelve Data (if you added
that key), then a CSV at `data/xauusd_m5.csv`. `m1: auto` fetches 7 days of
1-minute bars, because Yahoo only keeps that much; without M1 bars the
M5 + M1 rule reports no trades rather than pretending. If you ever do have a CSV
export, upload it to `data/xauusd_m5.csv` and pick `source: csv`.

Read the report like this: **PF** above 1.0 is positive, **avg R** is the average
result per trade in units of risk, **maxDD** is the worst run of losses. Fewer
than 30 trades is noise. The bottom line is written for you in plain words.

## What will lose you money

- **Trading every signal blind.** The rules have not been shown to be profitable
  after costs. Test first, on demo, for weeks.
- **Risking more than 1% per trade.** At 0.5% you survive a normal losing run. At
  5% you do not.
- **Widening a stop** because the trade "just needs a bit more room".
- **Doubling after a loss.** The risk layer caps this, but you can still do it by
  hand.
- **Ignoring the message's timestamp.** A signal is a snapshot of a closed bar,
  not a live price.
- **Skipping the demo period** and going straight to real money.

## What is not tested here

Honest list of what I could not verify from this environment:

- **Telegram delivery.** The code path is tested with a dry run and with the
  missing-credentials case, but no message was ever sent to a real bot, because
  the token did not exist while this was built.
- **A real GitHub Actions run.** The workflows are written to the documented
  GitHub syntax but were not executed here; the first manual run is the real test.
- **Yahoo from GitHub's IP addresses.** It works from here. GitHub's runners use
  different IPs and Yahoo sometimes rate-limits datacenter traffic. If the alert
  job logs `DATA PROBLEM`, that is the likely cause, and the fix is to add the
  Twelve Data key.
- **Cron punctuality.** GitHub's scheduler is best-effort; the README says so,
  but no run here measured actual delay.
- **Real fills.** The backtest fills at the next bar's open with a fixed spread.
  Your broker will sometimes do worse.
- **The phone-only setup steps.** They follow GitHub's current mobile web UI, but
  I could not tap through them myself.
- **The news filter.** The free calendar publishes only the current week, so it
  protects future alerts and was never backtested. It also rate-limits: the job
  caches it for an hour and carries on without it if the fetch fails.
- **The spread filter.** The free feed has no per-bar spread, so it has never
  blocked anything in testing. It activates when a feed supplies one.
- **The score above 60.** Only six setups in the sample scored above 70, so the
  top of the range is unmeasured, not proven good.
- **The model in live use.** It was validated offline only, it is not connected to
  the alerts, and no forward test of it exists.

## What is in here

```
app/                 the alert job
  run.py             one scan: fetch, settle, evaluate, risk, send, log
  strategies.py      the four rules (the only implementation)
  features.py        indicator arrays, causal, shared by both halves
  risk.py            sizing and the filters that block bad ideas
  notify.py          Telegram / webhook / dry-run delivery
  data.py            price providers with fallbacks
  state.py           what survives between runs
research/            the research half
  run_backtest.py    CLI: data, costs, walk-forward, report.md
  compare_filters.py one filter at a time, same data
  score_study.py     score buckets and threshold calibration
  fetch_data.py      downloads the sample data the studies use
  ml/                the setup-quality model: dataset, training, validation
  goldbacktest/      engine, costs, metrics, walk-forward, report
  goldbacktest/fetch.py   free data with fallbacks
  goldbacktest/strategies/shared.py   adapter onto app/strategies.py
tests/               app tests, no network needed
.github/workflows/   signals.yml (every 5 min), backtest.yml (manual)
```

The two halves share one strategy implementation on purpose: what you tested is
what sends the alert. `research/` can also run the engine's own older copies of
the rules with `--rules native`, kept for comparison only.

## If you ever get a computer

```bash
pip install -r requirements.txt
python -m unittest discover -s tests        # app tests, offline
python research/run_backtest.py --source yahoo --rules shared --m1 auto --out report_out
python -m app.run --dry-run                 # one scan, prints instead of sending
```
