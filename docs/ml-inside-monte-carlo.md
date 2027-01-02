# ML inside Monte Carlo

Can a neural network make Monte Carlo pricing cheaper without making the price less
trustworthy? This study tried it on autocallable notes that depend on the worst of 2 to
10 stocks. It ran from 2026-12-23 to 25, and the app's
[several-stocks page](https://aish-ml-pricer-frontend.up.railway.app/worst-of) now uses the result.

## Result

Two questions were tested, each with its pass rule written down before the test.

**1. A new note arrives. What prices it fastest? The network, by about 3 times.** One network,
trained once, priced 30 notes it had never seen. The time covers everything
done for the note, including any fitting. The rival is whichever is faster for that note: the plain
engine, or a classical hedge fitted on the spot.

| Stocks | Against the fastest rival (95% interval) | Against the plain engine |
| ---: | ---: | ---: |
| 3 | 3.2× (2.8–3.6) | 5.2× |
| 5 | 3.1× (2.8–3.5) | 4.9× |
| 10 | 3.2× (2.9–3.5) | 4.6× |

These are for an error of ±0.001. At ±0.0005 the network was 3.0 to 3.1 times faster than the rival
and 5.6 to 6.5 times faster than the engine. The rule needed every interval's lower end to
reach 2, and the lowest was 2.71. With 2 stocks, which the rule did not cover, the gain was
2.4 to 2.6 times.

**2. If each method may train on one note for as long as it likes, does ML still win by 2 times?
Not proven.** This was the first question, with one network trained for each note. It
was 1.77, 2.03 and 2.10 times faster than the best classical hedge at 3, 5 and 10 stocks, but the
best lower end was 1.88, so it missed. The general network from question 1 is 1.6 to 1.7 times
faster than that classical hedge.

"Faster" compares the time needed to reach the same standard error, on one thread of a desktop, with
the network's own running time included.

## How it works

Earlier work asked a model to replace the simulation. It was as accurate as only 500 to 1,000
paths, and it could not say how wrong it was. Here the simulation still sets the price,
and the network only removes noise.

- **The network is a hedge.** Along each simulated path it holds a mix of the stocks, and
  its trading gains are subtracted from the payoff. A good hedge cancels most of the
  payoff's randomness, so fewer paths are needed.
- **It cannot bias the price.** The average gain of any such strategy is exactly zero in the
  model, whatever the network does. A bad network costs speed, not accuracy. A test in this
  repository scrambles the network's weights and checks that the price does not move.
- **It also uses squares.** After a plain hedge, about half of the remaining noise with 10 stocks
  came from curvature: the error grows with the square of a move. So the network also
  holds squared moves, with their known average taken off.
- **One network serves every note.** A larger network reads the note's terms once, in about a
  millisecond, and writes the weights of the small network that runs on every path. It learned
  from random notes, with new ones at every step, so it had no fixed set to memorise.

## Was the comparison fair?

- **The classical hedge got the network's ideas.** In question 2 it was given the same arithmetic,
  the same squared terms and slightly more training paths. This decided the outcome: against the
  version without squares, the network would have passed.
- **The audit was sealed.** The network, the scoring code and the rules were committed before the 30
  notes were opened, and they were opened once.
- **The error bars were checked.** They covered the true price in 94.75% of 400 runs.
- **Slow cases were counted.** The network was slower than the plain engine in 2 of 120 cases. Both
  were easy notes on 2 stocks, where one or two batches are enough either way.

## A bug the audit found

The audit passed, yet the network's prices were above the engine's in 85 of 120 cases. That is too
many for luck. The fault was in the research engine. It fitted its correction on each batch of
paths and then applied it to the same batch, which made its prices about 0.00004 too low. More
batches do not average that away. With the bias removed, the average gap is zero.

The app fits the correction on the first batch only and then keeps it fixed.

## In the app

- `src/final/worst_of/` holds the engine and the network in plain NumPy. A test
  checks it against numbers frozen from the audited research code, on the same random draws.
- The weights are a 250 KB file. Its checksum is verified when it is loaded, and without it the page prices
  the plain way and says so.
- Inputs outside the range the network was tested on are refused.
- CI fails if ML is not at least 2 times faster than the plain engine on a 5-stock note.

## Limits

- The model is simple: constant volatility, and one correlation for every pair of stocks.
- **The simple model makes the page's prices too high.** In real markets volatility rises when a stock
  falls, which is called skew. A later test fitted a richer market, with skew and a separate
  correlation for each pair, to the option prices and price history of 16 large US stocks on one
  day. Over 24 random notes the page's model was about 3%, 4% and 6% too high with 3, 5 and 10
  stocks. Skew is the cause: separate correlations alone move the price slightly the other way. The
  real error is probably larger, because the fitted skew is too mild for deep falls.
- **The price stays unbiased for the model it uses,** and the error bar is about that model only. In
  the richer market this network keeps about 56% to 67% of its speed-up over the fastest rival. The
  [test](https://github.com/aish21/ml-pricer/blob/research/ml-monte-carlo/research/ml-monte-carlo/stages/m0-realistic-markets.md)
  is on the research branch.
- It covers new one-year notes only, and prices, not risk numbers such as delta and vega.
- With one stock, an earlier version of the network was no better than the classical hedge, so the
  one-stock page does not use it.

## Where the details are

The code, every plan written before its run, a log of every run including the failed ones, and the raw
results are on the
[`research/ml-monte-carlo`](https://github.com/aish21/ml-pricer/tree/research/ml-monte-carlo/research/ml-monte-carlo)
branch. The [last stage](https://github.com/aish21/ml-pricer/blob/research/ml-monte-carlo/research/ml-monte-carlo/stages/r4-one-network.md)
covers question 1, and
[the one before](https://github.com/aish21/ml-pricer/blob/research/ml-monte-carlo/research/ml-monte-carlo/stages/r3a-value-function.md)
question 2.
