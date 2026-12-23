import { AnimatePresence, motion } from "motion/react";
import { useSyncExternalStore } from "react";
import { cn } from "@/lib/utils";

type Item = { id: number; text: string; tone: "ok" | "warn" };
let items: Item[] = [];
let n = 0;
const subs = new Set<() => void>();
const emit = () => subs.forEach((f) => f());
const subscribe = (f: () => void) => {
  subs.add(f);
  return () => {
    subs.delete(f);
  };
};

export function toast(text: string, tone: Item["tone"] = "ok") {
  const id = ++n;
  items = [...items.slice(-2), { id, text, tone }];
  emit();
  setTimeout(() => {
    items = items.filter((t) => t.id !== id);
    emit();
  }, 4000);
}

export function Toaster() {
  const list = useSyncExternalStore(subscribe, () => items);
  return (
    <div
      className="pointer-events-none fixed bottom-4 right-4 z-50 flex flex-col gap-2"
      role="status"
      aria-live="polite"
    >
      <AnimatePresence>
        {list.map((t) => (
          <motion.div
            key={t.id}
            layout
            initial={{ opacity: 0, x: 30, scale: 0.95 }}
            animate={{
              opacity: 1,
              x: 0,
              scale: 1,
              transition: { type: "spring", bounce: 0.2, duration: 0.5 },
            }}
            exit={{ opacity: 0, x: 20, transition: { duration: 0.2 } }}
            className={cn(
              "glass pointer-events-auto rounded-xl border px-4 py-2.5 text-sm shadow-lg",
              t.tone === "warn" ? "border-warn/50 text-warn" : "border-border",
            )}
          >
            {t.text}
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}
