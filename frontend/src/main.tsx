import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "@/App";
import { initTheme } from "@/lib/theme";
import "./index.css";

initTheme();   // apply saved light/dark before first paint (no flash)

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
