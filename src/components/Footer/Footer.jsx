const CONTRIBUTORS = [
  { name: "Abdallah Elwasify", url: "https://github.com/Elwasify" },
  { name: "Amr Mohamed", url: "https://github.com/amr332723" },
  { name: "Ahmed Yosry", url: "https://github.com/ahmedYousry730" },
];

export default function Footer() {
  return (
    <footer className="mt-12 border-t border-zinc-800/70 bg-black/75">
      <div className="mx-auto max-w-6xl px-3 py-6 sm:px-6 lg:px-8">
        <div className="flex flex-col items-center justify-center gap-4 lg:flex-row lg:gap-10">
          <span className="whitespace-nowrap text-[11px] font-medium uppercase tracking-[0.18em] text-[#C7AE6A] sm:text-xs">
            Project contributors
          </span>
          <div className="flex w-full items-center justify-center gap-x-4 min-[400px]:gap-x-6 sm:gap-x-8 lg:w-auto">
            {CONTRIBUTORS.map((person) => (
              <a
                key={person.url}
                href={person.url}
                target="_blank"
                rel="noreferrer"
                className="whitespace-nowrap py-2 text-xs text-zinc-300 transition-colors duration-200 hover:text-[#C7AE6A] active:text-[#C7AE6A] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[#C7AE6A] min-[400px]:text-[13px] sm:text-sm"
              >
                {person.name}
              </a>
            ))}
          </div>
        </div>
      </div>
    </footer>
  );
}
