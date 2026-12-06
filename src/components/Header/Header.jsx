import { Sparkles, BarChart3, SlidersHorizontal } from "lucide-react";

const NAV_ITEMS = [
  { href: "#playground", label: "Analyze", icon: Sparkles },
  { href: "#comparison", label: "Models", icon: BarChart3 },
  { href: "#advanced", label: "Details", icon: SlidersHorizontal },
];

export default function Header() {
  return (
    <header className="sticky top-0 z-50 border-b border-zinc-800/70 bg-black/85 backdrop-blur-lg">
      <div className="mx-auto max-w-6xl px-3 sm:px-6 lg:px-8">
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 py-2 sm:py-2.5">
          <div className="flex shrink-0 items-center gap-2.5 sm:gap-3">
            <a
              href="#top"
              aria-label="NER Explorer home"
              className="rounded-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#C7AE6A]"
            >
              <img
                src="/ner-mark.png"
                alt="NER"
                className="ner-logo-mark h-8 w-10 shrink-0 object-contain sm:h-9 sm:w-12"
              />
            </a>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[#C7AE6A]/25 bg-[#C7AE6A]/[0.07] px-2.5 py-1 text-xs font-medium text-[#d5c28f]">
              <span
                className="h-1.5 w-1.5 rounded-full bg-[#C7AE6A]"
                aria-hidden="true"
              />
              CRF Model
            </span>
          </div>

          <nav
            aria-label="Primary navigation"
            className="order-3 flex w-full items-center gap-1 rounded-xl border border-zinc-800/80 bg-zinc-950/70 p-1 sm:order-none sm:w-auto sm:gap-1.5 sm:border-0 sm:bg-transparent sm:p-0"
          >
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <a
                  key={item.href}
                  href={item.href}
                  className="inline-flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-lg px-1.5 py-1.5 text-xs font-medium text-zinc-300 transition-all duration-200 hover:bg-zinc-900/80 hover:text-white focus-visible:outline-2 focus-visible:outline-[#C7AE6A] sm:min-h-9 sm:flex-initial sm:px-3 sm:text-sm"
                >
                  <Icon className="h-3.5 w-3.5 shrink-0 text-[#C7AE6A]" />
                  <span>{item.label}</span>
                </a>
              );
            })}
          </nav>
        </div>
      </div>
    </header>
  );
}
