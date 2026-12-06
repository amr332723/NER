import {
  Database,
  GitBranch,
  Layers,
  Cpu,
  WandSparkles,
  ChartNoAxesColumnIncreasing,
} from "lucide-react";
import { DATASET_STATS } from "../../data/constants";

const TRAIN_SIZE = "38,367";
const TEST_SIZE = "9,592";
const NON_ENTITY_SHARE = "84.66%";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "Load and group",
    detail: "Group tokens by sentence with their POS tags and BIO labels.",
    icon: Database,
  },
  {
    step: "02",
    title: "Train/test split",
    detail: `Sentence-level 80/20 split: ${TRAIN_SIZE} training and ${TEST_SIZE} test sentences.`,
    icon: GitBranch,
  },
  {
    step: "03",
    title: "Pad sequences",
    detail: "MAXLEN 43 (99th percentile) for BiLSTM batching.",
    icon: Layers,
  },
  {
    step: "04",
    title: "CRF features",
    detail:
      "Word affixes and shape, capitalization, PTB POS, and a -2 to +2 context window.",
    icon: WandSparkles,
  },
  {
    step: "05",
    title: "Train three models",
    detail:
      "CRF with L-BFGS, PyTorch BiLSTM, and DistilBERT evaluated on a 5K/1K subset.",
    icon: Cpu,
  },
  {
    step: "06",
    title: "Entity-level evaluation",
    detail: "Strict seqeval entity-level Precision, Recall, and Micro F1.",
    icon: ChartNoAxesColumnIncreasing,
  },
];

const STATS = [
  {
    label: "Dataset size",
    value: DATASET_STATS.sentences.toLocaleString(),
    caption: "sentences",
    icon: Database,
  },
  {
    label: "Train / test",
    value: "80 / 20",
    caption: `${TRAIN_SIZE} / ${TEST_SIZE} sentences`,
    icon: GitBranch,
  },
  {
    label: "Total tokens",
    value: DATASET_STATS.tokens.toLocaleString(),
    caption: `${NON_ENTITY_SHARE} non-entity (O)`,
    icon: Layers,
  },
  {
    label: "Entity types",
    value: `${DATASET_STATS.entityTypesCount} types`,
    caption: "17 BIO labels",
    icon: Cpu,
  },
];

export default function PipelineOverview() {
  return (
    <section id="pipeline" className="scroll-mt-28 sm:scroll-mt-24 space-y-6">
      <div>
        <p className="mb-2 text-xs font-semibold uppercase tracking-[0.24em] text-[#C7AE6A]">
          Data &amp; pipeline
        </p>
        <h2 className="text-2xl sm:text-3xl font-semibold tracking-[-0.03em] text-white">
          Dataset &amp; training process
        </h2>
        <p className="text-sm text-zinc-400 mt-1">
          {DATASET_STATS.corpus} | 17 BIO labels (B-, I-, and O) across 8 entity
          types.
        </p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
        {STATS.map((stat) => {
          const Icon = stat.icon;
          return (
            <div
              key={stat.label}
              className="rounded-2xl bg-zinc-950/75 border border-zinc-800/90 p-4 sm:p-5"
            >
              <Icon className="w-4 h-4 text-[#C7AE6A] mb-3" />
              <p className="text-xs uppercase tracking-wide text-zinc-500">
                {stat.label}
              </p>
              <p className="text-xl sm:text-2xl font-bold font-mono text-white mt-1">
                {stat.value}
              </p>
              <p className="text-xs text-zinc-500">{stat.caption}</p>
            </div>
          );
        })}
      </div>

      <div className="relative rounded-2xl border border-zinc-800/90 bg-zinc-950/75 p-5 sm:p-6 overflow-hidden">
        <div className="pointer-events-none absolute left-10 right-10 top-[57px] hidden h-px bg-gradient-to-r from-[#C7AE6A]/30 via-[#C7AE6A]/50 to-[#C7AE6A]/30 lg:block" />
        <div className="relative grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
          {PIPELINE_STEPS.map((item) => {
            const Icon = item.icon;
            return (
              <div
                key={item.step}
                className="relative rounded-xl border border-zinc-800/90 bg-black/35 p-4 flex flex-col gap-2.5"
              >
                <div className="flex items-center justify-between">
                  <span className="relative z-10 inline-flex h-8 w-8 items-center justify-center rounded-full border border-[#C7AE6A]/25 bg-zinc-950 text-[#C7AE6A]">
                    <Icon className="h-4 w-4" />
                  </span>
                  <span className="text-xs font-mono text-zinc-500">
                    {item.step}
                  </span>
                </div>
                <h3 className="text-sm font-semibold text-white">
                  {item.title}
                </h3>
                <p className="text-xs text-zinc-400 leading-relaxed">
                  {item.detail}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
