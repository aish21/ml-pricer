import { Link } from "react-router";
import styles from "./Header.module.css";

export function Header() {
  return (
    <header className={styles.header}>
      <div className={styles.inner}>
        <div className={styles.brand}>
          <Link to="/" className={styles.title}>
            ML Pricer
          </Link>
          <span className={styles.subtitle}>Monte Carlo pricing for Phoenix autocallables</span>
        </div>
        <nav className={styles.nav} aria-label="Primary">
          <Link to="/how-it-works">How it works</Link>
          <a href="https://github.com/aish21/ml-pricer" target="_blank" rel="noreferrer">
            GitHub
          </a>
        </nav>
      </div>
    </header>
  );
}
