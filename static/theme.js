"use strict";

(() => {
  const key = "gemulator.theme";
  const modes = ["light", "dark"];
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  let mode = "system";
  try {
    const saved = localStorage.getItem(key);
    if (modes.includes(saved)) mode = saved;
  } catch {
    // The switch also works when browser storage is unavailable.
  }

  function applyTheme() {
    const dark = mode === "dark" || (mode === "system" && system.matches);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    document.documentElement.dataset.themeMode = mode;
    document.querySelector('meta[name="color-scheme"]').content = dark ? "dark" : "only light";
    document.querySelector('meta[name="theme-color"]').content = dark ? "#202226" : "#f7f5ef";
    const toggle = document.getElementById("theme-toggle");
    if (toggle) {
      toggle.setAttribute("aria-pressed", String(dark));
      toggle.title = `当前${dark ? "深色" : "浅色"}，点击切换为${dark ? "浅色" : "深色"}`;
    }
  }

  function toggleTheme() {
    mode = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    try {
      localStorage.setItem(key, mode);
    } catch {
      // Keep the selected mode for this page even without persistence.
    }
    applyTheme();
  }

  applyTheme();
  system.addEventListener("change", applyTheme);
  window.addEventListener("storage", (event) => {
    if (event.key !== key && event.key !== null) return;
    mode = modes.includes(event.newValue) ? event.newValue : "system";
    applyTheme();
  });
  document.addEventListener("DOMContentLoaded", () => {
    applyTheme();
    document.getElementById("theme-toggle").addEventListener("click", toggleTheme);
  });
})();
