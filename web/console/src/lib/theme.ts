import { useEffect, useState } from "react";

export function useTheme() {
  const [dark, setDark] = useState(() =>
    document.documentElement.classList.contains("dark"),
  );
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("theme", dark ? "dark" : "light");
    } catch {
      // Storage blocked or full: the theme still applies for this visit.
    }
  }, [dark]);
  return { dark, toggle: () => setDark((d) => !d) };
}
