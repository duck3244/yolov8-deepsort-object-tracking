import { Download, ExternalLink, FileJson, Loader2, Trash2 } from "lucide-react";

import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { StatusBadge } from "@/components/status-badge";
import { useDeleteJob, useJobs } from "@/api/queries";
import { api, type JobDetail } from "@/api/client";
import { useSelection } from "@/stores/selection";

function formatDate(iso: string) {
  return new Date(iso).toLocaleString();
}

export function JobList() {
  const { data, isLoading, isError, error } = useJobs();

  if (isLoading) {
    return <p className="text-sm text-muted-foreground">불러오는 중…</p>;
  }
  if (isError) {
    return (
      <p className="text-sm text-destructive">
        잡 목록을 가져오지 못했습니다: {String(error)}
      </p>
    );
  }
  if (!data || data.length === 0) {
    return (
      <p className="text-sm text-muted-foreground">
        아직 업로드된 동영상이 없습니다.
      </p>
    );
  }

  return (
    <div className="grid gap-3">
      {data.map((job) => (
        <JobRow key={job.id} job={job} />
      ))}
    </div>
  );
}

function JobRow({ job }: { job: JobDetail }) {
  const del = useDeleteJob();
  const select = useSelection((s) => s.select);
  const isActive = job.status === "queued" || job.status === "running";
  const isDone = job.status === "done";

  return (
    <Card
      className={isDone ? "cursor-pointer transition-colors hover:bg-accent/40" : ""}
      onClick={(e) => {
        if (!isDone) return;
        if ((e.target as HTMLElement).closest("[data-no-select]")) return;
        select(job.id);
      }}
    >
      <CardContent className="flex flex-col gap-3 p-4">
        <div className="flex items-center gap-4">
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2">
              <span className="truncate text-sm font-medium">
                {job.filename}
              </span>
              <StatusBadge status={job.status} />
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              {formatDate(job.created_at)}
            </p>
          </div>
          <div data-no-select>
            <Button
              variant="ghost"
              size="icon"
              onClick={() => del.mutate(job.id)}
              disabled={job.status === "running" || del.isPending}
              aria-label="delete"
            >
              <Trash2 className="h-4 w-4" />
            </Button>
          </div>
        </div>

        {isActive && (
          <p className="flex items-center gap-2 text-xs text-muted-foreground">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            {job.status === "queued" ? "대기 중…" : "처리 중…"}
          </p>
        )}

        {isDone && (
          <div className="flex flex-wrap gap-2 pt-1" data-no-select>
            <a
              className={buttonVariants({ variant: "outline", size: "sm" })}
              href={api.videoUrl(job.id)}
              target="_blank"
              rel="noreferrer"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              원본 재생
            </a>
            <a
              className={buttonVariants({ variant: "outline", size: "sm" })}
              href={api.resultUrl(job.id)}
              target="_blank"
              rel="noreferrer"
              download
            >
              <Download className="h-3.5 w-3.5" />
              결과 동영상
            </a>
            <a
              className={buttonVariants({ variant: "outline", size: "sm" })}
              href={api.tracksUrl(job.id)}
              target="_blank"
              rel="noreferrer"
            >
              <FileJson className="h-3.5 w-3.5" />
              트랙 JSON
            </a>
          </div>
        )}

        {job.status === "error" && job.error && (
          <p className="text-xs text-destructive">{job.error}</p>
        )}
      </CardContent>
    </Card>
  );
}
