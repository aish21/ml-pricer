import { useEffect } from "react";
import { Link, useLocation } from "react-router";
import { BarrierLadder } from "../components/BarrierLadder/BarrierLadder";
import styles from "./HowItWorksPage.module.css";

const STUDY =
  "https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-vs-monte-carlo-v1.md";
const RESEARCH_LOG = "https://github.com/aish21/ml-pricer/blob/master/docs/research-log.md";
const ML_INSIDE =
  "https://github.com/aish21/ml-pricer/blob/master/docs/ml-inside-monte-carlo.md";
const CHART = `${import.meta.env.BASE_URL}surrogate-vs-monte-carlo.svg`;

export function HowItWorksPage() {
  // The router changes the address without the browser's own jump to a section.
  const { hash } = useLocation();
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView();
  }, [hash]);

  return (
    <article className={styles.page}>
      <div>
        <h1 className={styles.title}>How it works</h1>
        <p className={styles.lede}>
          ML Pricer prices a Phoenix autocallable note by Monte Carlo.
        </p>
      </div>

      <section className={styles.section} aria-labelledby="note-heading">
        <h2 id="note-heading">The note</h2>
        <p>
          A Phoenix autocallable is a note on one stock or fund. Its levels are percentages of the
          reference level, the underlier&rsquo;s starting price. A note on several stocks follows
          the one that has done worst. On each observation date:
        </p>
        <ul>
          <li>
            At or above the coupon barrier, the note pays a coupon, plus, with memory, any missed
            earlier.
          </li>
          <li>At or above the autocall level, it also repays par and ends early.</li>
        </ul>
        <p>
          At maturity an uncalled note repays par, unless the underlier was at or below the
          knock-in barrier on any date of the simulation grid (252 equal steps, plus the observation
          dates) and ends below the reference; then it repays the final level over the reference, a loss.
        </p>
        <figure className={`${styles.figure} ${styles.ladder}`}>
          <BarrierLadder />
          <figcaption>
            The default note and an example path: no coupon at 3 months, a coupon at 6, called at
            9.
          </figcaption>
        </figure>
      </section>

      <section className={styles.section} aria-labelledby="mc-heading">
        <h2 id="mc-heading">Monte Carlo</h2>
        <p>
          The pricer simulates underlier paths from today&rsquo;s spot, using the market&rsquo;s
          rates, dividend yields and volatility by maturity. It applies the note&rsquo;s rules to
          each path and averages the discounted cashflows into the price. The spread across
          paths gives a standard error and 95% confidence interval. It adds paths until the chosen
          accuracy is reached, within one second, or two for several stocks. A fixed seed makes a run that meets its target
          repeatable.
        </p>
      </section>

      <section className={styles.section} aria-labelledby="ml-heading">
        <h2 id="ml-heading">Can ML replace it?</h2>
        <p>
          The research trained a gradient-boosted tree model (LightGBM) on Monte Carlo prices.
        </p>
        <figure className={`${styles.figure} ${styles.wide}`}>
          <a className={styles.chartLink} href={CHART} target="_blank" rel="noreferrer">
            <img
              src={CHART}
              width={1130}
              height={444}
              alt="Error against time per price for the surrogate and two Monte Carlo estimators"
            />
            <span className={styles.open}>Open the full-size chart</span>
          </a>
          <figcaption>
            Average error against time per price, on 1,000 fresh cases against 65,536-path reference
            prices. The study also covered a barrier reverse convertible; this app prices the
            Phoenix only.
          </figcaption>
        </figure>
        <p>
          The model&rsquo;s average error is about 0.6% of notional: less accurate than 2,000-path
          Monte Carlo and only a few times faster than equally accurate Monte Carlo, so it does not
          replace the production price. Through a compiled predictor it is about
          20&ndash;40&times; faster, useful where many approximate prices are needed.
        </p>
        <p>
          The model the app runs in shadow, trained for live markets, is less accurate: about 1.5%
          of notional on average. Monte Carlo matches that with about 20 paths in about a
          millisecond, faster than the model&rsquo;s 2.7 ms, so the app prices with Monte Carlo.{" "}
          <a href={STUDY} target="_blank" rel="noreferrer">
            Read the full study
          </a>{" "}
          or the{" "}
          <a href={RESEARCH_LOG} target="_blank" rel="noreferrer">
            research log
          </a>
          .
        </p>
      </section>

      <section id="ml-inside" className={styles.section} aria-labelledby="ml-inside-heading">
        <h2 id="ml-inside-heading">Can ML speed it up?</h2>
        <p>
          Yes, for notes on several stocks. Along each simulated path a small network trades the
          stocks, and its gains are subtracted from the payoff. In the model a trade earns nothing on
          average, so the price stays unbiased however poor the network is. A good one cancels most
          of the randomness, so far fewer paths are needed.
        </p>
        <p>
          One network, trained once, prices any note in its range. In a sealed test on 30 notes it
          had never seen, it was about 3&times; faster than the best alternative for 3, 5 and 10
          stocks, and about 5&times; faster than the plain engine at &plusmn;0.001.{" "}
          <Link to="/worst-of">Try it on your own basket</Link> or{" "}
          <a href={ML_INSIDE} target="_blank" rel="noreferrer">
            read the write-up
          </a>
          .
        </p>
      </section>

      <p className={styles.back}>
        <Link to="/">Back to the pricer</Link>
      </p>
    </article>
  );
}
