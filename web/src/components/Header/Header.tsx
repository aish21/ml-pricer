import { NavLink } from "react-router";
import styles from "./Header.module.css";

export function Header() {
  return (
    <header className={styles.header}>
      <div className={styles.inner}>
        <div className={styles.brand}>
          <NavLink to="/" end className={styles.title}>
            ML Pricer
          </NavLink>
          <span className={styles.subtitle}>Monte Carlo pricing for Phoenix autocallables</span>
        </div>
        <nav className={styles.nav} aria-label="Primary">
          <NavLink to="/" end className={styles.link}>
            One stock
          </NavLink>
          <NavLink to="/worst-of" className={styles.link}>
            Several stocks
          </NavLink>
          <NavLink to="/how-it-works" className={styles.link}>
            How it works
          </NavLink>
          <a href="https://github.com/aish21/ml-pricer" target="_blank" rel="noreferrer">
            GitHub
          </a>
        </nav>
      </div>
    </header>
  );
}
