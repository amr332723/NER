import { Cpu } from "lucide-react";
import { MODEL_COMPARISON } from "../../data/constants";

const BASELINE = 84.66;

export default function ModelComparison() {
  return (
    <section id="comparison" className="scroll-mt-28 sm:scroll-mt-24 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-[0.24em] text-[#C7AE6A]">
            Performance
          </p>
          <h2 className="text-2xl sm:text-3xl font-semibold tracking-[-0.03em] text-white">
            Model comparison
          </h2>
          <p className="mt-1 max-w-2xl text-sm text-zinc-400">
            Compare entity-level F1 and token accuracy. Only CRF runs live;
            BiLSTM and DistilBERT results are from offline evaluation.
          </p>
        </div>
        <span className="text-xs text-zinc-500">
          All-O token baseline:{" "}
          <span className="font-mono text-zinc-300">{BASELINE}%</span>
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {MODEL_COMPARISON.map((m) => (
          <article
            key={m.name}
            className={`relative overflow-hidden rounded-2xl p-5 sm:p-6 border ${
              m.live
                ? "border-[#C7AE6A]/40 bg-zinc-950/90"
                : "border-zinc-800/90 bg-zinc-950/65"
            }`}
          >
            {m.live && (
              <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-[#C7AE6A]/70 to-transparent" />
            )}
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-lg font-semibold text-white">
                  {m.shortName}
                </h3>
                <p className="mt-1 text-xs text-zinc-500">
                  {m.live
                    ? "Deployed"
                    : m.subset
                      ? "Subset evaluation"
                      : "Offline evaluation"}
                </p>
              </div>
              {m.live ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#C7AE6A]/35 bg-[#C7AE6A]/10 px-2.5 py-1 text-xs font-semibold text-[#e3d6b4]">
                  <span className="h-2 w-2 rounded-full bg-[#C7AE6A]" />
                  Runs live
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-400">
                  <Cpu className="h-3.5 w-3.5" />
                  Offline
                </span>
              )}
            </div>

            <div className="mt-5 grid grid-cols-[1.35fr_1fr] gap-2">
              <div className="rounded-xl border border-zinc-800/80 bg-black/35 p-3.5">
                <p className="text-xs uppercase tracking-wide text-zinc-500">
                  Entity Micro F1
                </p>
                <p
                  className={`mt-1.5 font-mono text-2xl font-bold ${m.live ? "text-[#C7AE6A]" : "text-white"}`}
                >
                  {(m.entityF1 * 100).toFixed(2)}%
                </p>
              </div>
              <div className="rounded-xl border border-zinc-800/80 bg-black/25 p-3.5">
                <p className="text-xs uppercase tracking-wide text-zinc-500">
                  Token Acc.
                </p>
                <p className="mt-1.5 font-mono text-xl font-semibold text-zinc-300">
                  {(m.tokenAccuracy * 100).toFixed(2)}%
                </p>
              </div>
            </div>

            <p className="mt-4 min-h-[60px] text-xs leading-relaxed text-zinc-400">
              {m.description}
            </p>
            <p
              className={`mt-3 border-t border-zinc-800/80 pt-3 text-xs ${m.subset ? "text-[#d5c28f]" : "text-zinc-500"}`}
            >
              {m.note}
            </p>
          </article>
        ))}
      </div>

      <div className="rounded-2xl border border-zinc-800/90 bg-zinc-950/75 p-5 sm:p-6 backdrop-blur-xl">
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-zinc-200">
            Accuracy vs. entity performance
          </h3>
          <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-zinc-500" />
              Token accuracy
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#C7AE6A]" />
              Entity F1
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-3 w-px bg-zinc-300" />
              All-O baseline ({BASELINE}%)
            </span>
          </div>
        </div>
        <div className="space-y-5">
          {MODEL_COMPARISON.map((m) => (
            <div key={m.shortName}>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-zinc-200">
                  {m.shortName}
                  {m.subset && (
                    <span className="ml-2 font-normal text-[#d5c28f]">
                      (subset)
                    </span>
                  )}
                </span>
                <span className="font-mono text-zinc-400">
                  Acc {(m.tokenAccuracy * 100).toFixed(2)}% · F1{" "}
                  <span className="text-[#d5c28f]">
                    {(m.entityF1 * 100).toFixed(2)}%
                  </span>
                </span>
              </div>
              <div className="relative space-y-2">
                <div
                  className="pointer-events-none absolute -top-1 bottom-[-4px] w-px bg-zinc-300/50 z-10"
                  style={{ left: `${BASELINE}%` }}
                />
                <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-900">
                  <div
                    className="h-full rounded-full bg-zinc-500"
                    style={{ width: `${m.tokenAccuracy * 100}%` }}
                  />
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-zinc-900">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-[#b99a45] via-[#C7AE6A] to-[#e3d6b4]"
                    style={{ width: `${m.entityF1 * 100}%` }}
                  />
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
