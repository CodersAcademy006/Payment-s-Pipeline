import { PageHeader } from "@/components/Page";
import { Card } from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useSystem } from "@/lib/api";

const COLS = ["Payment", "Status", "Method", "Created"];

export default function Payments() {
  const { data, isPending } = useSystem();
  const n = data?.counts?.transactions;
  return (
    <>
      <PageHeader
        title="Payments"
        sub="Every payment with its status next to the amount. The list stays closed until sign-in exists (R2), so row-level data is never exposed without authentication."
      />
      <Card className="overflow-hidden p-0">
        <Table>
          <TableHeader>
            <TableRow>
              {COLS.map((c) => (
                <TableHead key={c}>{c}</TableHead>
              ))}
              <TableHead className="text-right">Amount</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            <TableRow className="hover:bg-transparent">
              <TableCell colSpan={5} className="py-16 text-center">
                <div className="text-sm font-medium">
                  {isPending
                    ? "Loading"
                    : n === 0
                      ? "No payments yet"
                      : "Payments list is locked"}
                </div>
                <p className="mx-auto mt-1 max-w-md text-sm text-muted-foreground">
                  {isPending
                    ? "Asking the API."
                    : n === 0
                      ? "/payment/process returns 501 on purpose. Payments appear here once the ledger and the payment state machine ship (R3)."
                      : "Sign-in and object-level authorization land in R2."}
                </p>
              </TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </Card>
    </>
  );
}
