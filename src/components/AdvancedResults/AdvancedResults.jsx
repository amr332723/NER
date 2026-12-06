import { useEffect, useState } from "react";
import { ChevronDown, AlertTriangle, Maximize2, X } from "lucide-react";
import { ENTITY_META, PER_ENTITY_METRICS } from "../../data/constants";

const MICRO_AVG = { precision: "0.8557", recall: "0.8429", f1: "0.8493" };
const MACRO_AVG = { precision: "0.7363", recall: "0.6243", f1: "0.6623" };
const TOTAL_SUPPORT = "22,386";

function CollapsibleCard({ title, subtitle, defaultOpen = false, children }) {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="rounded-2xl bg-zinc-950/75 border border-zinc-800/90 overflow-hidden backdrop-blur-xl transition-colors duration-300 hover:border-zinc-700/90">
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        className="w-full px-5 sm:px-6 py-4 flex items-center justify-between gap-4 text-left hover:bg-zinc-900/50 transition-colors cursor-pointer focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-[#C7AE6A]"
      >
        <div>
          <h3 className="text-base font-semibold text-white">{title}</h3>
          {subtitle && (
            <p className="text-xs text-zinc-400 mt-0.5">{subtitle}</p>
          )}
        </div>
        <ChevronDown
          className={`w-5 h-5 shrink-0 transition-transform duration-200 ${
            open ? "rotate-180 text-[#C7AE6A]" : "text-zinc-400"
          }`}
        />
      </button>
      {open && (
        <div className="animate-result-enter px-5 sm:px-6 pb-6 pt-2 border-t border-zinc-800/80">
          {children}
        </div>
      )}
    </div>
  );
}

export default function AdvancedResults() {
  const [zoomed, setZoomed] = useState(false);

  useEffect(() => {
    if (!zoomed) return;

    const previousOverflow = document.body.style.overflow;
    const handleKeyDown = (e) => {
      if (e.key === "Escape") setZoomed(false);
    };

    document.body.style.overflow = "hidden";
    window.addEventListener("keydown", handleKeyDown);

    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [zoomed]);

  return (
    <section id="advanced" className="scroll-mt-28 sm:scroll-mt-24 space-y-5">
      <div>
        <p className="mb-2 text-xs font-semibold uppercase tracking-[0.24em] text-[#C7AE6A]">
          Technical details
        </p>
        <h2 className="text-2xl sm:text-3xl font-semibold tracking-[-0.03em] text-white">
          Advanced results
        </h2>
        <p className="text-sm text-zinc-400 mt-1">
          Per-entity scores, training plots, and the CRF feature configuration.
        </p>
      </div>

      <div className="rounded-xl border border-[#C7AE6A]/20 bg-[#C7AE6A]/[0.06] p-4 flex items-start gap-3">
        <AlertTriangle className="w-5 h-5 text-[#C7AE6A] shrink-0 mt-0.5" />
        <p className="text-xs sm:text-sm text-zinc-300 leading-relaxed">
          <strong className="text-white">Token accuracy baseline:</strong> In
          the GMB test split, <strong className="text-white">84.66%</strong> of
          tokens are non-entities (<code className="text-[#d5c28f]">O</code>).
          Predicting <code className="text-[#d5c28f]">O</code> for every token
          reaches that accuracy but detects no entities. Strict{" "}
          <code className="text-[#d5c28f]">seqeval</code> Micro F1 measures
          complete entity spans.
        </p>
      </div>

      <div className="space-y-3">
        <CollapsibleCard
          title={`Per-Entity CRF Metrics (${TOTAL_SUPPORT} Gold Entities)`}
          subtitle={`Micro F1: ${MICRO_AVG.f1} | Macro F1: ${MACRO_AVG.f1} | 9,592 test sentences`}
        >
          <div className="overflow-x-auto pt-2">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-zinc-800 text-xs uppercase tracking-wider text-zinc-400">
                <tr>
                  <th className="py-2.5 pr-3">Entity</th>
                  <th className="py-2.5 px-3">Precision</th>
                  <th className="py-2.5 px-3">Recall</th>
                  <th className="py-2.5 px-3">F1</th>
                  <th className="py-2.5 pl-3 text-right">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/80">
                {PER_ENTITY_METRICS.map((row) => {
                  const meta = ENTITY_META[row.type] || {
                    pill: "bg-zinc-700 text-white",
                    color: "#C7AE6A",
                  };
                  return (
                    <tr key={row.type} className="hover:bg-zinc-950/60">
                      <td className="py-2.5 pr-3">
                        <span
                          className={`inline-block rounded px-2 py-0.5 text-xs font-bold ${meta.pill}`}
                        >
                          {row.type}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 font-mono text-zinc-200">
                        {row.precision.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 font-mono text-zinc-200">
                        {row.recall.toFixed(4)}
                      </td>
                      <td className="py-2.5 px-3 font-mono font-bold text-white">
                        <div className="flex items-center gap-2">
                          <span>{row.f1.toFixed(4)}</span>
                          <div className="hidden sm:block w-20 h-1.5 rounded-full bg-zinc-900 overflow-hidden">
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${row.f1 * 100}%`,
                                backgroundColor: meta.color,
                              }}
                            />
                          </div>
                        </div>
                      </td>
                      <td className="py-2.5 pl-3 font-mono text-right text-zinc-400">
                        {row.support.toLocaleString()}
                      </td>
                    </tr>
                  );
                })}
                <tr className="bg-zinc-950/80 font-semibold border-t border-zinc-700">
                  <td className="py-2.5 pr-3 text-[#C7AE6A]">Micro Avg</td>
                  <td className="py-2.5 px-3 font-mono text-zinc-100">
                    {MICRO_AVG.precision}
                  </td>
                  <td className="py-2.5 px-3 font-mono text-zinc-100">
                    {MICRO_AVG.recall}
                  </td>
                  <td className="py-2.5 px-3 font-mono text-[#C7AE6A]">
                    {MICRO_AVG.f1}
                  </td>
                  <td className="py-2.5 pl-3 font-mono text-right text-zinc-200">
                    {TOTAL_SUPPORT}
                  </td>
                </tr>
                <tr className="bg-zinc-950/40 text-zinc-400">
                  <td className="py-2 pr-3">Macro Avg</td>
                  <td className="py-2 px-3 font-mono">{MACRO_AVG.precision}</td>
                  <td className="py-2 px-3 font-mono">{MACRO_AVG.recall}</td>
                  <td className="py-2 px-3 font-mono">{MACRO_AVG.f1}</td>
                  <td className="py-2 pl-3 font-mono text-right">
                    {TOTAL_SUPPORT}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </CollapsibleCard>

        <CollapsibleCard
          title="Training and evaluation plots"
          subtitle="Entity distribution, sequence length, model performance, per-entity F1, confusion matrix, and support."
        >
          <div className="space-y-3 pt-2">
            <p className="flex items-center justify-end gap-1.5 text-xs text-zinc-400">
              <Maximize2 className="w-3.5 h-3.5 text-[#C7AE6A]" />
              Click the image to view full size
            </p>
            <button
              type="button"
              onClick={() => setZoomed(true)}
              aria-label="View full-size plots"
              className="block w-full rounded-xl overflow-hidden bg-white border border-[#C7AE6A]/35 p-3 cursor-zoom-in focus-visible:outline-2 focus-visible:outline-[#C7AE6A]"
            >
              <img
                src="/ner_visualizations.png"
                alt="NER visualizations including entity distribution, sentence length, token accuracy vs F1, per-entity F1, CRF confusion matrix, and support"
                className="w-full h-auto object-contain"
              />
            </button>
          </div>
        </CollapsibleCard>

        <CollapsibleCard
          title="CRF features and POS alignment"
          subtitle="Context features, Penn Treebank POS tags, and L-BFGS training."
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 text-xs sm:text-sm text-zinc-300">
            <div className="rounded-xl bg-zinc-950 border border-zinc-800 p-4 space-y-1.5">
              <p className="font-semibold text-white">
                Token &amp; Context Features
              </p>
              <p className="text-zinc-400 leading-relaxed">
                Features include the lowercased word, prefixes and suffixes,
                capitalization and digit flags, word shape, Penn Treebank POS,
                and neighboring tokens from two positions on each side.
              </p>
            </div>
            <div className="rounded-xl bg-zinc-950 border border-zinc-800 p-4 space-y-1.5">
              <p className="font-semibold text-white">
                Penn Treebank POS Alignment
              </p>
              <p className="text-zinc-400 leading-relaxed">
                The GMB training data uses Penn Treebank tags. Inference uses
                spaCy <code className="text-[#d5c28f]">token.tag_</code> to keep
                POS features consistent with training.
              </p>
            </div>
          </div>
        </CollapsibleCard>
      </div>

      {zoomed && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Expanded NER visualizations"
          className="fixed inset-0 z-[60] bg-zinc-950/90 backdrop-blur-sm p-4 sm:p-8 flex items-center justify-center"
          onClick={() => setZoomed(false)}
        >
          <div
            className="relative max-w-5xl w-full max-h-[90vh] overflow-auto rounded-2xl bg-white p-3 sm:p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              type="button"
              autoFocus
              onClick={() => setZoomed(false)}
              aria-label="Close expanded visualization"
              className="sticky top-2 float-right rounded-full bg-zinc-900 text-white p-2 hover:bg-zinc-700 cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>
            <img
              src="/ner_visualizations.png"
              alt="Expanded NER visualizations"
              className="w-full h-auto"
            />
          </div>
        </div>
      )}
    </section>
  );
}
