import { useQuery } from "@tanstack/react-query";

export type System = {
  mode: "test";
  ready: boolean;
  checks: { database: boolean; migrations: boolean };
  schema: { current: string | null; head: string };
  currencies: { code: string; exponent: number }[];
  counts: { users: number; transactions: number } | null;
};

export function useSystem() {
  return useQuery({
    queryKey: ["system"],
    queryFn: async (): Promise<System> => {
      const res = await fetch("/api/v1/system");
      if (!res.ok) throw new Error(`system ${res.status}`);
      return res.json();
    },
    refetchInterval: 10_000,
    retry: false,
  });
}

/** Minor units to a display string using the currency exponent from the database. */
export function formatMinor(minor: number, currency: string, exponent: number) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency,
    minimumFractionDigits: exponent,
    maximumFractionDigits: exponent,
  }).format(minor / 10 ** exponent);
}
