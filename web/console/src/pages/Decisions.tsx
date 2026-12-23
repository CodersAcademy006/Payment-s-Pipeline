import { AnimatePresence, motion } from "motion/react";
import { ChevronDown } from "lucide-react";
import { useState } from "react";
import { PageHeader } from "@/components/Page";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { adrs } from "@/lib/adrs";
import { cn } from "@/lib/utils";

export default function Decisions() {
  const [open, setOpen] = useState<string | null>(null);
  const accepted = adrs.filter((a) => a.status === "Accepted").length;
  return (
    <>
      <PageHeader
        title="Decisions"
        sub={`${accepted} accepted, ${adrs.length - accepted} proposed and waiting for an answer. Read straight from docs/decisions in the repository.`}
      />
      <Card className="divide-y overflow-hidden p-0">
        {adrs.map((a) => {
          const isOpen = open === a.id;
          return (
            <div key={a.id}>
              <button
                onClick={() => setOpen(isOpen ? null : a.id)}
                aria-expanded={isOpen}
                className="press flex w-full items-center gap-4 px-5 py-4 text-left outline-none hover:bg-muted/50 focus-visible:bg-muted/50"
              >
                <span className="num w-10 text-xs text-muted-foreground">
                  {a.id}
                </span>
                <span className="flex-1 text-sm font-medium">{a.title}</span>
                <Badge
                  variant={a.status === "Accepted" ? "default" : "outline"}
                >
                  {a.status}
                </Badge>
                <ChevronDown
                  className={cn(
                    "size-4 text-muted-foreground transition-transform",
                    isOpen && "rotate-180",
                  )}
                  aria-hidden
                />
              </button>
              <AnimatePresence initial={false}>
                {isOpen && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: "auto", opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    className="overflow-hidden"
                  >
                    <div className="space-y-4 px-5 pb-5 pl-[4.5rem] text-sm">
                      {a.sections.map((s) => (
                        <div key={s.h}>
                          <div className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
                            {s.h}
                          </div>
                          <p className="mt-1 leading-relaxed">{s.body}</p>
                        </div>
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          );
        })}
      </Card>
    </>
  );
}
