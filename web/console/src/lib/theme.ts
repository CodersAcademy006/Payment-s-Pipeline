import { useEffect, useState, type MouseEvent } from "react";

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
  /** Circle grows from the click point; plain switch without View Transitions or with reduced motion. */
  function toggle(e?: MouseEvent) {
    const next = !dark;
    const apply = () => {
      document.documentElement.classList.toggle("dark", next);
      setDark(next);
    };
    if (
      !e ||
      !document.startViewTransition ||
      matchMedia("(prefers-reduced-motion: reduce)").matches
    )
      return apply();
    const { clientX: x, clientY: y } = e;
    const r = Math.hypot(
      Math.max(x, innerWidth - x),
      Math.max(y, innerHeight - y),
    );
    // ready rejects when the browser skips the transition (e.g. tab hidden); the theme still applied.
    document
      .startViewTransition(apply)
      .ready.then(() =>
        document.documentElement.animate(
          {
            clipPath: [
              `circle(0 at ${x}px ${y}px)`,
              `circle(${r}px at ${x}px ${y}px)`,
            ],
          },
          {
            duration: 600,
            easing: "cubic-bezier(0.16, 1, 0.3, 1)",
            pseudoElement: "::view-transition-new(root)",
          },
        ),
      )
      .catch(() => {});
  }
  return { dark, toggle };
}
