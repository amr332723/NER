import { useRef, useState } from "react";
import {
  Search,
  RotateCcw,
  Loader2,
  AlertCircle,
  Tag,
  Table2,
  Code2,
  Sparkles,
} from "lucide-react";
import { ENTITY_META, EXAMPLE_SENTENCES } from "../../data/constants";

const MAX_CHARS = 4000;

export default function NerPlayground() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [showRawTags, setShowRawTags] = useState(false);
  const requestInFlight = useRef(false);

  async function runAnalysis(inputText) {
    if (requestInFlight.current) return;

    const trimmed = inputText.trim();
    if (!trimmed) {
      setError("Enter some text to begin.");
      setResult(null);
      return;
    }
    if (inputText.length > MAX_CHARS) {
      setError(
        `Input is too long (${inputText.length.toLocaleString()} characters). Maximum allowed is ${MAX_CHARS.toLocaleString()}.`,
      );
      setResult(null);
      return;
    }

    requestInFlight.current = true;
    setLoading(true);
    setError("");
    try {
      const apiBaseUrl = (import.meta.env.VITE_API_URL || "").replace(
        /\/+$/,
        "",
      );
      const apiUrl = `${apiBaseUrl}/api/predict`;
      const response = await fetch(apiUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: inputText }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(
          data?.detail ||
            data?.error ||
            `Request failed with status ${response.status}`,
        );
      }
      if (!data) {
        throw new Error("The server returned an invalid response.");
      }
      setResult({
        ...data,
        sourceText: inputText,
        tokens: data.tokens || [],
        entities: data.entities || [],
      });
    } catch (err) {
      setError(err.message || "Failed to connect to the NER API.");
      setResult(null);
    } finally {
      requestInFlight.current = false;
      setLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    runAnalysis(text);
  }

  function handleExample(sample) {
    setText(sample);
    setError("");
    setResult(null);
  }

  function handleClear() {
    setText("");
    setResult(null);
    setError("");
  }

  function handleKeyDown(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runAnalysis(text);
    }
  }

  function renderHighlightedTokens() {
    const sourceText = result?.sourceText;
    if (typeof sourceText !== "string") return null;

    const entities = [...result.entities]
      .filter(
        (entity) =>
          Number.isInteger(entity.start_char) &&
          Number.isInteger(entity.end_char) &&
          entity.start_char >= 0 &&
          entity.end_char > entity.start_char &&
          entity.end_char <= sourceText.length,
      )
      .sort((a, b) => a.start_char - b.start_char);
    const items = [];
    let cursor = 0;

    entities.forEach((entity, index) => {
      if (entity.start_char < cursor) return;
      if (entity.start_char > cursor) {
        items.push(sourceText.slice(cursor, entity.start_char));
      }

      const meta = ENTITY_META[entity.type] || {
        bg: "bg-zinc-800",
        border: "border-zinc-600",
        text: "text-zinc-100",
      };
      items.push(
        <span
          key={`entity-${index}`}
          title={`${entity.type} entity`}
          data-entity-type={entity.type}
          className={`entity-highlight rounded-sm font-medium ${meta.bg} ${meta.text}`}
        >
          {sourceText.slice(entity.start_char, entity.end_char)}
        </span>,
      );
      cursor = entity.end_char;
    });

    if (cursor < sourceText.length) {
      items.push(sourceText.slice(cursor));
    }
    return items;
  }

  return (
    <section
      id="playground"
      className="relative z-20 max-w-3xl mx-auto -mt-9 sm:-mt-14 scroll-mt-28 sm:scroll-mt-24 space-y-4"
    >
      <div className="animate-prompt-enter rounded-[24px] border border-[#C7AE6A]/20 bg-zinc-950/95 p-2 shadow-[0_16px_40px_rgba(0,0,0,0.35)] transition-shadow duration-300 focus-within:border-[#C7AE6A]/45">
        <form onSubmit={handleSubmit}>
          <div className="relative">
            <Sparkles className="pointer-events-none absolute left-4 sm:left-5 top-4 sm:top-5 h-5 w-5 text-[#C7AE6A]" />
            <textarea
              id="ner-input"
              aria-label="Text to analyze"
              rows={3}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Paste English text to identify named entities."
              className="w-full min-h-[96px] sm:min-h-[108px] resize-none rounded-[17px] border border-transparent bg-zinc-900/75 py-4 pl-11 pr-4 sm:py-4 sm:pl-14 sm:pr-36 text-base sm:text-lg leading-relaxed text-zinc-100 outline-none placeholder:text-zinc-500 focus:border-[#C7AE6A]/30 focus:bg-zinc-900/95 transition-all duration-200"
            />
            <div className="mt-2 flex items-center justify-end gap-2 px-1 sm:mt-0 sm:px-0 sm:absolute sm:bottom-3.5 sm:right-3.5">
              {text && (
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={loading}
                  aria-label="Clear text"
                  className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl text-zinc-400 hover:bg-zinc-800 hover:text-white disabled:opacity-50 cursor-pointer transition-colors"
                >
                  <RotateCcw className="h-4 w-4" />
                </button>
              )}
              <button
                type="submit"
                disabled={loading}
                className="w-full sm:w-auto inline-flex h-10 items-center justify-center gap-2 rounded-xl bg-[#C7AE6A] px-5 text-sm font-semibold text-black shadow-lg shadow-[#C7AE6A]/10 hover:bg-[#d5c28f] hover:-translate-y-px active:translate-y-0 disabled:opacity-60 cursor-pointer transition-all"
              >
                {loading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Search className="h-4 w-4" />
                )}
                Analyze
              </button>
            </div>
          </div>
        </form>
        <div className="flex items-center justify-between px-2 pb-1 pt-2">
          <span className="inline-flex items-center gap-1.5 text-xs text-zinc-500">
            <span className="h-1.5 w-1.5 rounded-full bg-[#C7AE6A]" />
            CRF + spaCy
          </span>
          <span
            className={`text-xs font-mono ${text.trim().length > MAX_CHARS ? "text-rose-400" : "text-zinc-500"}`}
          >
            {text.length}/{MAX_CHARS}
          </span>
        </div>
      </div>

      <div className="flex flex-wrap justify-center gap-2">
        {EXAMPLE_SENTENCES.slice(0, 4).map((sample) => {
          const isSelected = text === sample;
          return (
            <button
              key={sample}
              type="button"
              onClick={() => handleExample(sample)}
              disabled={loading}
              className={`max-w-full rounded-full border px-3.5 py-2 text-xs backdrop-blur-md hover:-translate-y-0.5 disabled:opacity-50 cursor-pointer transition-all duration-200 ${
                isSelected
                  ? "border-[#C7AE6A]/60 bg-[#C7AE6A]/15 text-[#e3d6b4]"
                  : "border-zinc-800/90 bg-black/55 text-zinc-400 hover:border-[#C7AE6A]/45 hover:bg-zinc-900/80 hover:text-zinc-100"
              }`}
            >
              {sample.length > 56 ? `${sample.slice(0, 56)}...` : sample}
            </button>
          );
        })}
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 flex items-start gap-3 text-rose-200"
        >
          <AlertCircle className="h-5 w-5 shrink-0" />
          <p className="text-sm">{error}</p>
        </div>
      )}

      {loading && (
        <div className="animate-result-enter rounded-2xl border border-zinc-800 bg-zinc-950/80 p-10 text-center backdrop-blur-xl">
          <Loader2 className="mx-auto h-6 w-6 animate-spin text-[#C7AE6A]" />
          <p className="mt-3 text-sm text-zinc-400">Analyzing your text...</p>
        </div>
      )}

      {!loading && result && (
        <div className="animate-result-enter space-y-4 pt-2">
          <div className="rounded-2xl border border-zinc-800/90 bg-zinc-950/85 p-5 sm:p-6 shadow-[0_18px_50px_rgba(0,0,0,0.25)] backdrop-blur-xl">
            <div className="mb-4 flex items-center justify-between gap-3">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Tag className="h-4 w-4 text-[#C7AE6A]" />
                Recognized text
              </h2>
              <span className="text-xs text-zinc-500">
                {result.entities.length}{" "}
                {result.entities.length === 1 ? "entity" : "entities"}
              </span>
            </div>
            <div className="rounded-xl border border-zinc-800/70 bg-black/50 p-4 sm:p-6 leading-loose whitespace-pre-wrap">
              {renderHighlightedTokens()}
            </div>
            <div className="mt-4 flex flex-wrap gap-1.5 pt-3 border-t border-zinc-800/60">
              {Object.entries(ENTITY_META).map(([key, meta]) => (
                <span
                  key={key}
                  className="inline-flex items-center gap-1 rounded-md border border-zinc-800/90 bg-black/40 px-2 py-0.5 text-xs text-zinc-400"
                >
                  <span
                    className={`rounded px-1 py-px text-xs font-bold ${meta.pill}`}
                  >
                    {key}
                  </span>
                  {meta.label}
                </span>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-zinc-800/90 bg-zinc-950/85 p-5 sm:p-6 shadow-[0_18px_50px_rgba(0,0,0,0.25)] backdrop-blur-xl">
            <div className="mb-4 flex items-center justify-between gap-3">
              <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
                <Table2 className="h-4 w-4 text-[#C7AE6A]" />
                Extracted entities
              </h2>
              <button
                type="button"
                onClick={() => setShowRawTags((prev) => !prev)}
                aria-expanded={showRawTags}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 px-3 py-1.5 text-xs text-zinc-300 hover:border-[#C7AE6A]/40 hover:text-white cursor-pointer transition-colors"
              >
                <Code2 className="h-3.5 w-3.5" />
                {showRawTags ? "Hide tags" : "Show tags"}
              </button>
            </div>

            {result.entities.length === 0 ? (
              <p className="rounded-xl border border-zinc-800 p-4 text-center text-sm text-zinc-500">
                No named entities detected.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-zinc-800 text-xs uppercase tracking-wider text-zinc-500">
                    <tr>
                      <th className="py-2.5 pr-3">Entity</th>
                      <th className="px-3 py-2.5">Type</th>
                      <th className="px-3 py-2.5">Category</th>
                      <th className="py-2.5 pl-3 text-right">Span</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/70">
                    {result.entities.map((ent, idx) => {
                      const meta = ENTITY_META[ent.type] || {
                        label: ent.type,
                        pill: "bg-zinc-700 text-white",
                      };
                      return (
                        <tr
                          key={`${ent.text}-${idx}`}
                          className="hover:bg-zinc-900/50"
                        >
                          <td className="py-3 pr-3 font-semibold text-white">
                            {ent.text}
                          </td>
                          <td className="px-3 py-3 whitespace-nowrap">
                            <span
                              className={`inline-block rounded px-2 py-0.5 text-xs font-bold ${meta.pill}`}
                            >
                              {ent.type}
                            </span>
                          </td>
                          <td className="px-3 py-3 text-zinc-400">
                            {meta.label}
                          </td>
                          <td className="py-3 pl-3 text-right font-mono text-xs text-zinc-500 whitespace-nowrap">
                            [{ent.start_token}, {ent.end_token}]
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {showRawTags && (
              <div className="mt-4 overflow-x-auto rounded-xl border border-zinc-800">
                <table className="w-full text-left text-xs sm:text-sm">
                  <thead className="border-b border-zinc-800 text-zinc-500">
                    <tr>
                      <th className="px-3 py-2">Token</th>
                      <th className="px-3 py-2">POS</th>
                      <th className="px-3 py-2">BIO</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-800/70 font-mono">
                    {result.tokens.map((tok, idx) => (
                      <tr
                        key={idx}
                        className={tok.tag !== "O" ? "bg-[#C7AE6A]/10" : ""}
                      >
                        <td className="px-3 py-1.5 text-zinc-100">
                          {tok.token}
                        </td>
                        <td className="px-3 py-1.5 text-zinc-500">{tok.pos}</td>
                        <td
                          className={`px-3 py-1.5 font-semibold ${tok.tag !== "O" ? "text-[#d5c28f]" : "text-zinc-500"}`}
                        >
                          {tok.tag}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
