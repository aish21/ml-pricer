# ML inside Monte Carlo

Can a neural network make Monte Carlo pricing cheaper without making the price less
trustworthy? This study tried it on autocallable notes that depend on the worst of 3 to
10 stocks. It ran on 2026-12-23 and 24. The app does not use the result.

## Result

The network made pricing 6.6 to 7.3 times faster than the app's kind of engine at the same
error. A classical method gets about half of that without ML. Against that method, given
the same ideas and as much data, the network was about twice as fast:

| Stocks | Network, against the engine | Best classical method, against the engine | Network ÷ classical (95% interval) |
| ---: | ---: | ---: | ---: |
| 3 | 6.65× | 3.75× | 1.77 (1.70–1.85) |
| 5 | 7.22× | 3.56× | 2.03 (1.88–2.20) |
| 10 | 7.33× | 3.50× | 2.10 (1.83–2.37) |

**It missed its target.** The rule, set before the test, was that the lower end of an
interval had to reach 2. The best was 1.88. So the programme stopped here.

"Faster" compares the time needed to reach the same standard error, on one thread, with
the network's own running time included. Training is separate: 10 to 35 minutes for each note.

## How it works

Earlier work asked a model to replace the simulation. It was as accurate as only 500 to 1,000
paths, and it could not say how wrong it was. Here the simulation still sets the price,
and the network only removes noise.

- **The network is a hedge.** Along each simulated path it holds a mix of the stocks, and
  its trading gains are subtracted from the payoff. A good hedge cancels most of the
  payoff's randomness, so fewer paths are needed.
- **It cannot bias the price.** The average gain of any such strategy is exactly zero in the
  model, whatever the network does. A bad network costs speed, not accuracy. In the final
  test no method differed from long reference runs by more than chance allows.
- **It also uses squares.** After a plain hedge, about half of the remaining noise with 10 stocks
  came from curvature: the error grows with the square of a move. So the network also
  holds squared moves, with their known average taken off. That removed 69% of the curved noise,
  and made the network 1.74 times faster than the one without squares (1.57–1.94).

## Was the comparison fair?

The classical method is the same kind of hedge, fitted by regression. Before the final test it
got three improvements:

1. the faster arithmetic that the network used;
2. the same squared terms;
3. 16.8 million training paths, against the network's 14.7 million. It had been getting 4.2 million,
   and a check showed that this was holding it back.

This decided the outcome. Without the squares, the classical method would have been beaten
by enough to pass: the lower ends would have been 2.01 at 5 stocks and 2.00 at 10. An earlier version of the
network had also looked 1.79 times faster than the best classical method at 10 stocks. Against
the improved one, that was 1.20.

## Limits

- One network prices one note. Against the engine, the training pays off only after about 1,800 to
  2,700 prices of that note at ±0.001. One network for many notes was the next step, and was not tried.
- The final test used 6 notes, simulated under a simple model with one correlation between all stocks.
  The averages at 5 and 10 stocks are above 2, but 6 notes cannot settle whether the true value is.
- The app prices notes on one stock. There, an earlier version of the network was no better
  than the classical hedge.

## Where the details are

The code, every plan written before its run, a log of every run including the failed ones, and the raw
results are on the
[`research/ml-monte-carlo`](https://github.com/aish21/ml-pricer/tree/research/ml-monte-carlo/research/ml-monte-carlo)
branch. The [last stage](https://github.com/aish21/ml-pricer/blob/research/ml-monte-carlo/research/ml-monte-carlo/stages/r3a-value-function.md)
has the full findings and the sources.
