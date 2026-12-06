import { StrictMode, useEffect } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App.jsx";

const MINIMUM_LOADER_MS = 1600;

function AppWithInitialLoader() {
  useEffect(() => {
    let hideTimeoutId;
    const frameId = window.requestAnimationFrame(() => {
      const loader = window.__nerInitialLoader;
      if (!loader) return;

      const remainingTime = Math.max(
        0,
        MINIMUM_LOADER_MS - (performance.now() - loader.startedAt),
      );
      hideTimeoutId = window.setTimeout(() => loader.hide(), remainingTime);
    });

    return () => {
      window.cancelAnimationFrame(frameId);
      window.clearTimeout(hideTimeoutId);
    };
  }, []);

  return <App />;
}

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <AppWithInitialLoader />
  </StrictMode>,
);
