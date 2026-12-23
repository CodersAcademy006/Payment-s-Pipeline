import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import {
  BookMarked,
  CreditCard,
  LayoutDashboard,
  Moon,
  Server,
  Sun,
} from "lucide-react";
import { useEffect, useRef } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router";
import { Toaster, toast } from "@/components/Toaster";
import { useSystem } from "@/lib/api";
import { useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";
import Decisions from "@/pages/Decisions";
import Overview from "@/pages/Overview";
import Payments from "@/pages/Payments";
import System from "@/pages/System";

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/payments", label: "Payments", icon: CreditCard },
  { to: "/system", label: "System", icon: Server },
  { to: "/decisions", label: "Decisions", icon: BookMarked },
];

function StatusDot() {
  const { data, isError, isPending, dataUpdatedAt } = useSystem();
  const state = isPending
    ? "checking"
    : isError
      ? "offline"
      : data.ready
        ? "ready"
        : "not ready";
  const label =
    state === "ready"
      ? "DB connected, schema current"
      : state === "not ready"
        ? "DB or schema not ready"
        : state === "offline"
          ? "API offline"
          : "Checking";
  const checked = dataUpdatedAt
    ? new Date(dataUpdatedAt).toLocaleTimeString("en-GB", {
        timeStyle: "short",
      })
    : null;
  const color =
    state === "ready"
      ? "bg-ok"
      : state === "checking"
        ? "bg-muted-foreground"
        : "bg-warn";
  return (
    <div
      className="flex items-center gap-2 text-xs text-muted-foreground"
      role="status"
    >
      <span className="relative flex size-2">
        {state === "ready" && (
          <span className="absolute inline-flex size-full animate-ping rounded-full bg-ok opacity-50 motion-reduce:hidden" />
        )}
        <span
          className={cn("relative inline-flex size-2 rounded-full", color)}
        />
      </span>
      <span>
        {label}
        {checked && <span className="block opacity-70">checked {checked}</span>}
      </span>
    </div>
  );
}

/** Toast when the API changes state; the first reading is silent. */
function useApiToasts() {
  const { data, isError } = useSystem();
  const state = isError
    ? "offline"
    : data
      ? data.ready
        ? "ready"
        : "degraded"
      : null;
  const prev = useRef<string | null>(null);
  useEffect(() => {
    if (state === null) return;
    const p = prev.current;
    prev.current = state;
    if (p === null || p === state) return;
    if (state === "offline") toast("API went offline", "warn");
    else if (state === "ready") toast("API is back, database ready");
    else toast("API is up, database or schema not ready", "warn");
  }, [state]);
}

export default function App() {
  const { dark, toggle } = useTheme();
  useApiToasts();
  const location = useLocation();
  const reduce = useReducedMotion();
  return (
    <div className="flex min-h-dvh gap-0 md:gap-2 md:p-3">
      <aside className="glass sticky top-0 z-10 hidden h-dvh w-56 shrink-0 flex-col rounded-2xl border border-sidebar-border p-3 md:top-3 md:flex md:h-[calc(100dvh-1.5rem)]">
        <div className="px-2 pb-6 pt-2">
          <div className="text-sm font-semibold tracking-tight">
            Payments Console
          </div>
          <div className="text-xs text-muted-foreground">
            Sandbox. No real money.
          </div>
        </div>
        <nav className="flex flex-col gap-1" aria-label="Main">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className="press relative rounded-lg px-3 py-2 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {({ isActive }) => (
                <>
                  {isActive && (
                    <motion.span
                      layoutId="nav-active"
                      className="absolute inset-0 rounded-lg bg-sidebar-accent"
                      transition={{
                        type: "spring",
                        bounce: 0.15,
                        duration: 0.35,
                      }}
                    />
                  )}
                  <span
                    className={cn(
                      "relative flex items-center gap-2.5",
                      isActive ? "text-foreground" : "text-muted-foreground",
                    )}
                  >
                    <Icon className="size-4" aria-hidden />
                    {label}
                  </span>
                </>
              )}
            </NavLink>
          ))}
        </nav>
        <div className="mt-auto flex items-center justify-between px-2 pb-1">
          <StatusDot />
          <button
            onClick={toggle}
            className="press grid size-8 place-items-center rounded-lg text-muted-foreground outline-none hover:bg-sidebar-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
            aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}
          >
            {dark ? <Sun className="size-4" /> : <Moon className="size-4" />}
          </button>
        </div>
      </aside>

      <main className="mx-auto min-w-0 max-w-6xl flex-1 px-4 py-6 md:px-8 md:py-8">
        <div className="mb-4 rounded-lg border border-warn/40 bg-warn/10 px-3 py-1.5 text-center text-xs font-medium tracking-wide text-warn md:hidden">
          SANDBOX · NO REAL MONEY
        </div>
        <nav
          className="glass mb-6 flex gap-1 overflow-x-auto rounded-xl border border-sidebar-border p-1 md:hidden"
          aria-label="Main"
        >
          {NAV.map(({ to, label }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              className={({ isActive }) =>
                cn(
                  "press rounded-lg px-3 py-1.5 text-sm",
                  isActive ? "bg-sidebar-accent" : "text-muted-foreground",
                )
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
        <AnimatePresence mode="wait">
          <motion.div
            key={location.pathname}
            initial={{
              opacity: 0,
              y: 8,
              ...(reduce ? {} : { filter: "blur(6px)" }),
            }}
            animate={{
              opacity: 1,
              y: 0,
              ...(reduce ? {} : { filter: "blur(0px)" }),
            }}
            exit={{ opacity: 0, y: -4, transition: { duration: 0.12 } }}
          >
            <Routes location={location}>
              <Route path="/" element={<Overview />} />
              <Route path="/payments" element={<Payments />} />
              <Route path="/system" element={<System />} />
              <Route path="/decisions" element={<Decisions />} />
              <Route
                path="*"
                element={
                  <div className="text-muted-foreground">Page not found.</div>
                }
              />
            </Routes>
          </motion.div>
        </AnimatePresence>
      </main>
      <Toaster />
    </div>
  );
}
