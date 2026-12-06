import Starfield from "../Starfield";

export default function HeroSection() {
  return (
    <section className="relative max-w-6xl mx-auto overflow-hidden rounded-[28px] min-h-[280px] sm:min-h-[320px] lg:min-h-[340px] flex items-center justify-center border border-zinc-800/60 px-5 pt-9 pb-14 sm:px-10 sm:pt-12 sm:pb-20">
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-black/25 via-black/35 to-black/55" />
      <Starfield />
      <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-[#C7AE6A]/50 to-transparent" />
      <div className="animate-hero-enter relative z-10 max-w-4xl text-center">
        <p className="mb-5 text-[11px] sm:text-xs font-semibold uppercase tracking-[0.18em] sm:tracking-[0.32em] text-[#d5c28f]">
          GMB CORPUS | CRF MODEL
        </p>
        <h1 className="text-4xl sm:text-6xl lg:text-[72px] font-semibold tracking-[-0.035em] sm:tracking-[-0.055em] text-white leading-[1.08] sm:leading-[0.96]">
          Find meaning in every sentence.
        </h1>
        <p className="mt-5 mx-auto max-w-2xl text-sm sm:text-lg text-zinc-300 leading-relaxed">
          Explore people, places, organizations, dates, and events with live CRF
          analysis.
        </p>
      </div>
    </section>
  );
}
