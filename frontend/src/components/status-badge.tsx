import { Badge } from "@/components/ui/badge";
import type { JobStatus } from "@/api/client";

const VARIANT: Record<
  JobStatus,
  "default" | "secondary" | "destructive" | "success" | "warning"
> = {
  queued: "secondary",
  running: "warning",
  done: "success",
  error: "destructive",
};

export function StatusBadge({ status }: { status: JobStatus }) {
  return <Badge variant={VARIANT[status]}>{status}</Badge>;
}
