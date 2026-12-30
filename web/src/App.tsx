import { Route, Routes } from "react-router";
import { Header } from "./components/Header/Header";
import { HowItWorksPage } from "./pages/HowItWorksPage";
import { PricerPage } from "./pages/PricerPage";
import { WorstOfPage } from "./pages/WorstOfPage";

export function App() {
  return (
    <>
      <Header />
      <main>
        <Routes>
          <Route path="/" element={<PricerPage />} />
          <Route path="/worst-of" element={<WorstOfPage />} />
          <Route path="/how-it-works" element={<HowItWorksPage />} />
        </Routes>
      </main>
    </>
  );
}
