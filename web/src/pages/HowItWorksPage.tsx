import { Link } from "react-router";
import { BarrierLadder } from "../components/BarrierLadder/BarrierLadder";
import styles from "./HowItWorksPage.module.css";

const STUDY =
  "https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-vs-monte-carlo-v1.md";
const RESEARCH_LOG = "https://github.com/aish21/ml-pricer/blob/master/docs/research-log.md";
const CHART = `${import.meta.env.BASE_URL}surrogate-vs-monte-carlo.svg`;

export function HowItWorksPage() {
  return (
    <article className={styles.page}>
      <div>
        <h1 className={styles.title}>How it works</h1>
        <p className={styles.lede}>
          ML Pricer prices a Phoenix autocallable note by Monte Carlo simulation. Its research asks
          whether machine learning can do it faster.
        </p>
      </div>

      <section className={styles.section} aria-labelledby="note-heading">
        <h2 id="note-heading">The note</h2>
        <p>
          A Phoenix autocallable is a note on one stock or fund. Its levels are percentages of the
          reference level, the underlier&rsquo;s price at the start. On each observation date:
        </p>
        <ul>
          <li>
            At or above the coupon barrier, the note pays a coupon; with memory, it also pays any
            coupons missed earlier.
          </li>
          <li>At or above the autocall level, it also repays par and ends early.</li>
        </ul>
        <p>
          At maturity a note not yet called repays par, unless the underlier was at or below the
          knock-in barrier on any date of the simulation grid (252 equal steps, plus the observation
          dates) and ends below the reference level; then it repays the final level divided by the reference, a loss.
        </p>
        <figure className={`${styles.figure} ${styles.ladder}`}>
          <BarrierLadder />
          <figcaption>
            The default note, with an example path: no coupon at 3 months, a coupon at 6 months,
            called at 9 months.
          </figcaption>
        </figure>
      </section>

      <section className={styles.section} aria-labelledby="mc-heading">
        <h2 id="mc-heading">Monte Carlo</h2>
        <p>
          The pricer simulates underlier paths from today&rsquo;s spot, using the market&rsquo;s
          rates, dividend yields and volatility by maturity. It applies the note&rsquo;s rules to
          each path, discounts the cashflows and averages them into the price. The spread across
          paths gives a standard error and a 95% confidence interval. It adds paths until the chosen
          accuracy is reached, within one second. A fixed seed makes a run that meets its target
          repeatable.
        </p>
      </section>

      <section className={styles.section} aria-labelledby="ml-heading">
        <h2 id="ml-heading">Can ML do it faster?</h2>
        <p>
          The research trained a gradient-boosted tree model (LightGBM) on Monte Carlo prices, then
          tested it on fresh cases.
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
            prices. Lower left is better. The study also covered a barrier reverse
            convertible; this app prices the Phoenix only.
          </figcaption>
        </figure>
        <p>
          The model&rsquo;s average error is about 0.6% of notional: less accurate than 2,000-path
          Monte Carlo and only a few times faster than equally accurate Monte Carlo. Through a
          compiled predictor it is about 20&ndash;40&times; faster, useful where many approximate
          prices are needed.
        </p>
        <p>
          Monte Carlo reaches the surrogate&rsquo;s accuracy faster than the surrogate runs, so the
          app prices with Monte Carlo.{" "}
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

      <p className={styles.back}>
        <Link to="/">Back to the pricer</Link>
      </p>
    </article>
  );
}
