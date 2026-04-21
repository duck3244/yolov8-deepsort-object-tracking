import { useCallback, useRef, useState } from "react";
import { UploadCloud } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import { ApiError } from "@/api/client";
import { useCreateJob } from "@/api/queries";

const ACCEPTED = ".mp4,.avi,.mov,.mkv,.webm";

export function UploadCard() {
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const { mutate, isPending } = useCreateJob();

  const upload = useCallback(
    (file: File) => {
      setError(null);
      mutate(file, {
        onError: (err) =>
          setError(
            err instanceof ApiError ? err.message : "upload failed",
          ),
      });
    },
    [mutate],
  );

  return (
    <Card
      className={cn(
        "border-dashed transition-colors",
        dragging && "border-primary bg-accent/30",
      )}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files?.[0];
        if (file) upload(file);
      }}
    >
      <CardContent className="flex flex-col items-center justify-center gap-3 py-10">
        <UploadCloud className="h-8 w-8 text-muted-foreground" />
        <div className="text-center">
          <p className="text-sm font-medium">
            동영상 파일을 드래그하거나 아래 버튼으로 선택하세요
          </p>
          <p className="text-xs text-muted-foreground">
            지원 형식: mp4, avi, mov, mkv, webm
          </p>
        </div>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED}
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) upload(file);
            e.target.value = "";
          }}
        />
        <Button
          onClick={() => inputRef.current?.click()}
          disabled={isPending}
          size="sm"
        >
          {isPending ? "업로드 중…" : "파일 선택"}
        </Button>
        {error && <p className="text-xs text-destructive">{error}</p>}
      </CardContent>
    </Card>
  );
}
