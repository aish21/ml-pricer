# R4 and R5: one network for many notes

Plan written 2026-12-24 and approved the same day, before anything was trained.

## Why this stage

R3a's network is 6.6× to 7.3× faster than the app's kind of engine, but it is trained for
one note at a time and takes 10 to 35 minutes to fit. Nobody waits that long for a price. To
serve it, one network must price a note it has never seen, with no fitting.

**This is a new question, not a second try at the old one.** R3a asked whether ML beats the
best classical hedge when each may spend as long as it likes on a note. It missed its 2×
gate, and that result stands. R4 asks what is fastest when a new note arrives and the clock
starts then. The network and its classical rival both change, so the pass rule is new, and
it is fixed below before any training.

The programme said R4 would not start if R3a failed its gate. The product goal is the reason
to reopen it: the ML-assisted price is meant to be on the site.

## What the network has to beat

On a note seen for the first time there are two rivals:

- **The engine:** antithetic pairs and final-price controls, as the app does today,
  extended to several stocks.
- **A quick classical hedge**, fitted by regression when the request arrives, with the
  fitting time counted.

A planning measurement on the 3 tuning notes, one thread, gives the mean seconds to reach a 95%
half-width. The network column is R3a's per-note network with its fitting time
ignored, so it is roughly the best R4 can hope for.

| Stocks | Half-width | Engine | Best quick hedge, fit included | Per-note network, fit ignored |
| ---: | ---: | ---: | ---: | ---: |
| 3 | ±0.002 | 0.028 | 0.095 | 0.004 |
| 3 | ±0.001 | 0.11 | 0.15 | 0.016 |
| 3 | ±0.0005 | 0.46 | 0.38 | 0.064 |
| 10 | ±0.002 | 0.20 | 0.37 | 0.022 |
| 10 | ±0.001 | 0.79 | 0.73 | 0.089 |
| 10 | ±0.0005 | 3.1 | 2.2 | 0.36 |

Eight versions of the quick hedge were tried (12 or 48 dates, 8,192 or 32,768 paths, with and
without squares) and the best is shown. Three notes and 12 timed rounds make this a guide, not
a result.

It says two things. The quick hedge only pays for itself at tight targets, so
the engine is usually the rival. And at ±0.002 with 3 stocks everything is already fast,
so nobody would notice the network there. It matters with more stocks and tighter targets.

## The idea

```
 once per note                                   for every path
┌───────────────────────────────┐             ┌──────────────────────────────┐
│ barriers, coupon, rate,       │             │ how far each stock is above  │
│ correlation, dates            │   weights   │ the worst, the worst level,  │
│ each stock's vol and dividend ├────────────►│ knocked in?, missed coupons  │
│                               │  per date   │            ↓                 │
│ GENERATOR (larger, runs once) │             │ SMALL NETWORK (8-8, as now)  │
└───────────────────────────────┘             │            ↓                 │
                                              │ hedge gain, taken off payoff │
                                              └──────────────────────────────┘
```

- **The small network keeps R3a's form**, so its cost per path stays the same. Only the
  source of its weights changes: a generator writes them from the note's terms.
- **Any number of stocks.** The weights that belong to a stock are generated from that
  stock's own volatility and dividend plus the shared terms, by the same function for every
  stock. So 2 and 10 stocks use one model, and the order of the stocks cannot matter.
- **No bias, by the same proof.** The weights depend on the note's terms, never on the
  paths being priced. A note unlike the training notes is priced slowly, not wrongly.
- **Training.** Every step draws new notes and new paths, so there is no fixed set to
  memorise. The loss is each note's leftover variance divided by its variance under the
  engine. Without that, the noisiest notes would dominate.

Training one control over a family of problems is not new. Hinds and Tretyakov [1] train
once for a parametric family of models †, and Sun, Oates and Briol [2] share control
variates across related tasks †. The searches found no version for autocallable notes, which does not
prove there is none. († seen only in search extracts, to be read before being cited in a
write-up.)

## Steps

Each step has a rule that can stop the work.

### Step 0. A fair engine first

The engines keep simulating a path after its note has been called. Stopping those paths
should make every method cheaper. Freezing the final-price control at the call keeps its mean
known, so there is still no bias. Measure it on the tuning notes. If it is at least 10% faster
for the engine, every method gets it, including the engine.

**Result (entry 019): no gain, so no engine changes.** Mirrored paths are rarely called together.

### Step 1. Cheap check, 3 stocks only

Train on R1's note distribution, at most 2 hours, with three versions side by side:

| Version | What it tells us |
| --- | --- |
| Generator writes all weights | The main idea |
| Generator writes only the first layer's offsets | Whether something simpler is enough |
| All weights, but no hidden layers | Whether the network part is needed at all |

**Measure:** speed-up over the engine, as a share of the per-note network's, on the 3 tuning
notes.
**Go on if** the best version keeps at least 50%. Otherwise one diagnosis is allowed:
the same training on a narrower range of notes, to separate "too little training" from "too
many kinds of note". If that fails too, R4 stops.
**Prediction:** 60%.

**Settings, fixed before the run.** The generator is two networks with two hidden layers of 128
units, one for the note's numbers and one for each stock's. 25,000 steps, each on 16 notes with
128 antithetic pairs, so about 102 million paths from 100,000 different notes. That is 7 times
the paths of one per-note fit. Scoring uses 24 rounds of 16,384 paths, and counts the
generator's time once per round. That is harsh on the network, because a looser target needs
fewer paths but a price needs the generator only once.

**Result (entry 020): 109% kept, so step 2 goes ahead with the full version.** The other two kept
47% and 22%.

### Step 2. The full network

2 to 10 stocks, and a wider range of notes. R1's range stops at 40% volatility, and several of
the site's stocks can be above that.

| Input | R1's range | R4's range |
| --- | --- | --- |
| Volatility | 15–40% | 10–80% |
| Correlation, one number for all pairs | 0.2–0.8 | 0–0.9 |
| Dividend yield | 0–3% | 0–5% |
| Rate | 0–5% | 0–6% |
| Autocall level | 95–105% | 90–110% |
| Coupon barrier | 65–85% | 50–100%, at most the autocall level |
| Knock-in | 50–65% | 40–80%, at most the coupon barrier |
| Coupon per observation | 1–3% | 0.5–5% |
| Observations in the year | 4, 6, 12 | 2, 4, 12 and R1's 6 |

Still new issues, one year, constant volatility. Two sizes of small network (8-8 and 16-16)
train side by side, at most 12 hours, and the tuning notes pick one. It is then frozen.

**Settings, fixed before the run.** The full version only, as step 1 chose. 100,000 steps of the
same size as step 1's, so about 410 million paths from 400,000 different notes. Each pool of 64
notes has one number of stocks, drawn evenly from 2 to 10. Timed steps put this at about 9 hours
with 2 threads per process. Progress is saved, so a stopped run can carry on.

**Choosing the size.** 12 new notes from the wide range (seed 111) at 3, 5 and 10 stocks. The
network with the higher mean speed-up over the engine wins. The 3 older tuning notes are
reported too, but they cover only R1's range, and the site needs the wide one.

**One change to the loss.** Some wide-range notes are called at the first date on every sampled
path, so the engine's variance is zero and cannot be divided by. The loss adds 1e-4 to it. A
typical variance is 0.015. A note below the floor is quick to price without any help.

**Test of C4:** on R3a's 6 confirmation notes at 3, 5 and 10 stocks. Their per-note networks
already exist, and the general network will not have seen those notes. **C4 survives if** the
general network keeps at least 70% of the per-note speed-up over the engine at every size.
**Prediction:** 75%, lowest at 10 stocks.

If C4 fails, that is recorded, and step 3 still runs if the share is at least 40%. A network
that keeps half of a 7× gain can still be worth serving. C4 is about research, step 3 about use.

**Result (entries 021 and 022): C4 survives.** The 8-8 network was chosen, 6.59× against 6.39×. It
keeps 91%, 83% and 82% of the per-note speed-up at 3, 5 and 10 stocks.

### Step 3. Sealed audit (R5)

30 new notes from R4's range at 2, 3, 5 and 10 stocks, 120 cases. Opened once, after the
network, the code and the scoring script are committed.

**Pass rule for the site.** All five must hold:

1. **Speed.** At ±0.001 and ±0.0005, and at 3, 5 and 10 stocks, the network is at least 2×
   faster than the best rival. The lower end of the 95% interval must reach 2. The rival is
   the faster of the engine and the quick hedge, chosen case by case, with fitting time counted.
   The network's time includes the generator.
2. **No bias.** No price differs from a long independent run by more than the limit for 120
   tests.
3. **Honest error bars.** Reported 95% intervals hold the truth in at least 92% of 400 runs.
4. **Few losers.** At most 5% of cases, 6 of 120, run slower than the engine.
5. **Same answer in the app's code.** The production NumPy version gives the research
   version's prices on the same random numbers.

Two stocks are reported but not in rule 1, because the gain grows with the number of stocks.
**Prediction:** 3× to 5.5×.

The programme's original R5 rule compared against the best classical method with unlimited
fitting. That comparison is also reported, for the 6 confirmation notes, so the two
questions are never mixed up.

**How the rules are computed, fixed before the notes were opened.** `run_r5.py` does all of it,
and was rehearsed on two of the notes from seed 111.

- **The network** is `models/general.npz`, the 8-8 network of step 2.
- **Time to a target** is the one-off time plus whole blocks of 8,192 paths, at least one. The
  one-off time is the generator's for the network, and the fit's for a quick hedge.
- **The quick hedge** is all eight versions of the planning measurement: 12 or 48 dates, 8,192 or
  32,768 paths, with and without squares. The rival is the fastest of these eight and the engine
  in each case, picked after the fact. That favours the rival.
- **Rule 1** uses the geometric mean over the 30 notes, with a bootstrap over notes.
- **Rule 2** compares 2.1 million paths with the network against 8.4 million of the engine. If a
  case is over the limit, the rule fails. A repeat may explain it but does not change the verdict.
- **Rule 3** uses the first 25 notes at all four sizes, 4 runs each. A run stops when its own
  95% half-width reaches ±0.001, as the app does, and has at least two blocks.
- **Rule 4** counts a case if the network is slower than the engine at either target.
- **Rule 5** cannot be checked yet, because the app's version is written only if rules 1 to 4
  hold. It becomes a test in the first pull request, and the page stays hidden until it passes.

**Result (entries 023 and 024): rules 1 to 4 pass.** The network is 3.0× to 3.2× faster than the
fastest rival at 3, 5 and 10 stocks, and the lowest lower end is 2.71. Error bars held the truth in
94.75% of runs, and 2 of 120 cases were slower than the engine. The audit also exposed a small bias
in the research engine's own prices, about 0.00004. The network does not have it.

**Rule 5 passes too (entry 025),** so all five hold. The app's version agrees with this one on 4 notes,
one at each number of stocks.

## If it fails

The site does not get a general ML price. The fallback is a page with a few fixed notes, each
with its own trained network and labelled as such. That needs a new decision, because it is a
demonstration and not a pricer.

## Settings

| | |
| --- | --- |
| Seeds | 808 for training, 111 for choosing the size, 909 for the audit. Tuning (101) and R3a's confirmation (606) notes as before. The first version of this plan said 303, which are R2's notes |
| Scoring | Alone on the machine, one thread, blocks of 8,192 paths, methods alternating |
| Training limits | Step 1: 3 processes, 2 hours. Step 2: 2 processes of 2 threads, 12 hours |
| Audit limits | Reference prices on up to 5 processes. The scoring itself on one |
| Machine | Below-normal priority, a core and a few GB kept free. No container |

12 hours is about 40 times the paths of one per-note fit, going by R3a's fitting times.
Whether that is enough is what step 1 is for.

## Risks

| Risk | Response |
| --- | --- |
| One network cannot fit such different notes | Step 1 finds out in about 2 hours |
| The wide range costs accuracy where it matters | C4 is tested inside R1's range, the audit over the whole range |
| The gain is real but invisible at loose targets | Said openly here and on the page |
| The desktop is not the server | Speed-ups are measured on the desktop and checked again on Railway before launch |

## Sources

1. Neural variance reduction for stochastic differential equations. [arXiv 2209.12885](https://arxiv.org/abs/2209.12885) †
2. Meta-learning control variates: variance reduction with limited data. [arXiv 2303.04756](https://arxiv.org/abs/2303.04756) †
