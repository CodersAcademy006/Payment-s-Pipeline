import { Check, X } from "lucide-react";
import { ApiDown, PageHeader } from "@/components/Page";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatMinor, useSystem } from "@/lib/api";

function Check1({
  ok,
  label,
  detail,
}: {
  ok: boolean;
  label: string;
  detail: string;
}) {
  return (
    <div className="flex items-center justify-between gap-4 py-3">
      <div>
        <div className="text-sm font-medium">{label}</div>
        <div className="text-xs text-muted-foreground">{detail}</div>
      </div>
      <span
        className={ok ? "text-ok" : "text-warn"}
        role="img"
        aria-label={ok ? "passing" : "failing"}
      >
        {ok ? <Check className="size-4" /> : <X className="size-4" />}
      </span>
    </div>
  );
}

export default function System() {
  const { data, isError, isPending } = useSystem();
  if (isError)
    return (
      <>
        <PageHeader
          title="System"
          sub="Readiness, schema and reference data."
        />
        <ApiDown />
      </>
    );
  return (
    <>
      <PageHeader
        title="System"
        sub="Readiness, schema and reference data, read from the running API every 10 seconds."
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Readiness</CardTitle>
            <CardDescription>Same checks as /ready.</CardDescription>
          </CardHeader>
          <CardContent className="divide-y">
            {isPending ? (
              <Skeleton className="h-24" />
            ) : (
              <>
                <Check1
                  ok={data.checks.database}
                  label="Database"
                  detail="A query round-trips"
                />
                <Check1
                  ok={data.checks.migrations}
                  label="Migrations at head"
                  detail={`Current ${data.schema.current ?? "none"}, head ${data.schema.head}`}
                />
              </>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Currencies</CardTitle>
            <CardDescription>
              Amounts are integers in minor units. The exponent comes from the
              database.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Code</TableHead>
                  <TableHead className="text-right">Exponent</TableHead>
                  <TableHead className="text-right">
                    123456 minor units
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {data?.currencies.map((c) => (
                  <TableRow key={c.code}>
                    <TableCell className="font-medium">{c.code}</TableCell>
                    <TableCell className="num text-right">
                      {c.exponent}
                    </TableCell>
                    <TableCell className="num text-right">
                      {formatMinor(123456, c.code, c.exponent)}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
            {data && data.currencies.length === 0 && (
              <p className="pt-3 text-sm text-muted-foreground">
                No rows: run the migrations.
              </p>
            )}
          </CardContent>
        </Card>
      </div>
    </>
  );
}
