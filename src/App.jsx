import Header from "./components/Header";
import HeroSection from "./components/HeroSection";
import NerPlayground from "./components/NerPlayground";
import ModelComparison from "./components/ModelComparison";
import PipelineOverview from "./components/PipelineOverview";
import AdvancedResults from "./components/AdvancedResults";
import Footer from "./components/Footer";

export default function App() {
  return (
    <div
      id="top"
      className="relative min-h-screen flex flex-col overflow-x-clip bg-black text-zinc-100"
    >
      <div className="relative z-10 flex flex-1 flex-col">
        <Header />
        <main className="flex-1 w-full mx-auto px-4 sm:px-6 lg:px-8 pt-4 pb-10 sm:pt-6 sm:pb-12">
          <HeroSection />
          <NerPlayground />
          <div className="max-w-6xl mx-auto space-y-10 sm:space-y-12 mt-12 sm:mt-16">
            <ModelComparison />
            <PipelineOverview />
            <AdvancedResults />
          </div>
        </main>
        <Footer />
      </div>
    </div>
  );
}
