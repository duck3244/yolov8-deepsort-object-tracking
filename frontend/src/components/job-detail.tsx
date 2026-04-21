import { ArrowLeft, Download, ExternalLink, FileJson } from "lucide-react";

import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { StatusBadge } from "@/components/status-badge";
import { TrackingViewer } from "@/components/tracking-viewer";
import { ViewerSettings } from "@/components/viewer-settings";
import { api } from "@/api/client";
import { useJobs } from "@/api/queries";
import { useTracks } from "@/api/tracks";
import { cocoLabel } from "@/lib/coco";
import { useSelection } from "@/stores/selection";

export function JobDetail({ jobId }: { jobId: string }) {
  const clear = useSelection((s) => s.clear);
  const { data: jobs } = useJobs();
  const job = jobs?.find((j) => j.id === jobId);
  const { data: tracks, isLoading: tracksLoading, error: tracksError } =
    useTracks(job?.status === "done" ? jobId : undefined);

  if (!job) {
    return (
      <div className="space-y-4">
        <Button variant="ghost" size="sm" onClick={clear}>
          <ArrowLeft className="h-4 w-4" />
          목록으로
        </Button>
        <p className="text-sm text-muted-foreground">
          잡을 찾을 수 없습니다.
        </p>
      </div>
    );
  }

  const isDone = job.status === "done";

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-3">
        <Button variant="ghost" size="sm" onClick={clear}>
          <ArrowLeft className="h-4 w-4" />
          목록
        </Button>
        <div className="flex items-center gap-2 min-w-0">
          <h2 className="truncate text-base font-semibold">{job.filename}</h2>
          <StatusBadge status={job.status} />
        </div>
      </div>

      {!isDone && (
        <p className="text-sm text-muted-foreground">
          {job.status === "error"
            ? `실패: ${job.error ?? "unknown error"}`
            : "처리가 완료되면 비디오와 트랙 오버레이가 표시됩니다."}
        </p>
      )}

      {isDone && (
        <>
          {tracksLoading && (
            <p className="text-sm text-muted-foreground">
              트랙 데이터 로딩 중…
            </p>
          )}
          {tracksError && (
            <p className="text-sm text-destructive">
              트랙 로딩 실패: {String(tracksError)}
            </p>
          )}
          {tracks && (
            <>
              <ViewerSettings />
              <TrackingViewer videoUrl={api.videoUrl(job.id)} tracks={tracks} />
            </>
          )}

          {tracks && <TrackSummary tracks={tracks} />}

          <div className="flex flex-wrap gap-2">
            <a
              className={buttonVariants({ variant: "outline", size: "sm" })}
              href={api.resultUrl(job.id)}
              target="_blank"
              rel="noreferrer"
              download
            >
              <Download className="h-3.5 w-3.5" />
              결과 동영상 (.mp4)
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
            <a
              className={buttonVariants({ variant: "outline", size: "sm" })}
              href={api.videoUrl(job.id)}
              target="_blank"
              rel="noreferrer"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              원본 (새 탭)
            </a>
          </div>
        </>
      )}
    </div>
  );
}

function TrackSummary({
  tracks,
}: {
  tracks: NonNullable<ReturnType<typeof useTracks>["data"]>;
}) {
  const s = tracks.summary;
  const classes = Object.entries(s.detection_statistics.class_distribution)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);

  return (
    <Card>
      <CardContent className="grid grid-cols-2 gap-x-8 gap-y-2 p-4 text-sm sm:grid-cols-4">
        <Stat label="트랙 수" value={s.track_statistics.count} />
        <Stat
          label="평균 길이"
          value={`${s.track_statistics.avg_length.toFixed(1)} 프레임`}
        />
        <Stat
          label="총 검출"
          value={s.detection_statistics.total_detections}
        />
        <Stat
          label="평균 신뢰도"
          value={`${(s.detection_statistics.avg_confidence * 100).toFixed(1)}%`}
        />
        <div className="col-span-2 sm:col-span-4">
          <p className="text-xs text-muted-foreground">상위 클래스</p>
          <p className="mt-0.5">
            {classes
              .map(([cid, cnt]) => `${cocoLabel(Number(cid))}: ${cnt}`)
              .join(" · ")}
          </p>
        </div>
      </CardContent>
    </Card>
  );
}

function Stat({ label, value }: { label: string; value: number | string }) {
  return (
    <div>
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="font-medium">{value}</p>
    </div>
  );
}
