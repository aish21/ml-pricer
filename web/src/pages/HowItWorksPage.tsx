import { Link } from "react-router";
import { BarrierLadder } from "../components/BarrierLadder/BarrierLadder";
import styles from "./HowItWorksPage.module.css";

const STUDY =
  "https://github.com/aish21/ml-pricer/blob/research-v1/docs/surrogate-vs-monte-carlo-v1.md";
const RESEARCH_LOG = "https://github.com/aish21/ml-pricer/blob/master/docs/research-log.md";

export function HowItWorksPage() {
  return (
    <article className={styles.page}>
      <h1 className={styles.title}>How it works</h1>
      <p className={styles.lede}>
        ML Pricer prices a Phoenix autocallable note by Monte Carlo simulation. The research
        behind it asks whether machine learning can do it faster.
      </p>

      <section className={styles.section} aria-labelledby="note-heading">
        <h2 id="note-heading">The note</h2>
        <p>
          A Phoenix autocallable is a note linked to one stock or fund. Its levels are percentages
          of the reference level, the underlier&rsquo;s price when the note is struck. On each
          observation date:
        </p>
        <ul>
          <li>
            If the underlier is at or above the coupon barrier, the note pays a coupon. With memory,
            coupons missed earlier are paid too.
          </li>
          <li>If it is also at or above the autocall level, the note repays par and ends early.</li>
        </ul>
        <p>
          At maturity a surviving note repays par, unless the underlier fell to the knock-in
          barrier at any point and finishes below the reference level; then it repays the final
          level divided by the reference level, a loss.
        </p>
        <figure className={`${styles.figure} ${styles.ladder}`}>
          <BarrierLadder />
          <figcaption>
            The default note. This example path misses the coupon at the first date, earns it at
            the second and is called at the third.
          </figcaption>
        </figure>
      </section>

      <section className={styles.section} aria-labelledby="mc-heading">
        <h2 id="mc-heading">Monte Carlo</h2>
        <p>
          The pricer simulates thousands of paths for the underlier from today&rsquo;s spot, using
          the market&rsquo;s rates, dividend yields and volatility by maturity. It applies the
          note&rsquo;s rules along each path, discounts the cashflows and averages them to give the
          price. The spread across paths gives a standard error, so every price carries a 95%
          confidence interval. More paths narrow it but take longer; a fixed seed makes every run
          repeatable.
        </p>
      </section>

      <section className={styles.section} aria-labelledby="ml-heading">
        <h2 id="ml-heading">Can ML do it faster?</h2>
        <p>
          Monte Carlo repeats the whole simulation for every price. The research trained a
          gradient-boosted tree model (LightGBM) on Monte Carlo prices and measured it against
          Monte Carlo on fresh cases.
        </p>
        <figure className={`${styles.figure} ${styles.wide}`}>
          <img
            src={`${import.meta.env.BASE_URL}surrogate-vs-monte-carlo.svg`}
            width={1130}
            height={444}
            alt="Error against time per price for the surrogate and two Monte Carlo estimators"
          />
          <figcaption>
            Average error against time per price, on 1,000 fresh cases against 65,536-path
            reference prices. Lower and further left is better.
          </figcaption>
        </figure>
        <p>
          The model&rsquo;s average error is about 0.6% of notional: less accurate than the
          2,000-path default and only a few times faster than Monte Carlo of equal accuracy, so it
          does not replace the production price. Served through a compiled predictor it is about
          20&ndash;40&times; faster, which makes it useful where many approximate prices are
          needed, such as scenario grids or screening.
        </p>
        <p>
          The app therefore prices with Monte Carlo.{" "}
          <a href={STUDY} target="_blank" rel="noreferrer">
            Read the full study
          </a>
          , or the{" "}
          <a href={RESEARCH_LOG} target="_blank" rel="noreferrer">
            research log
          </a>{" "}
          for every study before it.
        </p>
      </section>

      <p className={styles.back}>
        <Link to="/">Back to the pricer</Link>
      </p>
    </article>
  );
}
