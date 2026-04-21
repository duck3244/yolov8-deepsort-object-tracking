import { useEffect, useRef, useState } from "react";

import type { FrameBox, TracksIndex } from "@/api/tracks";
import { cocoLabel } from "@/lib/coco";
import { useViewer } from "@/stores/viewer";

type VideoFrameCallback = (now: DOMHighResTimeStamp, metadata: { mediaTime: number; presentedFrames: number }) => void;
type VideoWithRVFC = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: VideoFrameCallback) => number;
  cancelVideoFrameCallback?: (id: number) => void;
};

function colorForTrack(id: number): string {
  // hash → hue in [0,360)
  const h = (id * 47) % 360;
  return `hsl(${h} 85% 55%)`;
}

interface DrawOptions {
  showBoxes: boolean;
  showLabels: boolean;
  minConfidence: number;
}

function drawFrame(
  ctx: CanvasRenderingContext2D,
  boxes: FrameBox[] | undefined,
  width: number,
  height: number,
  opts: DrawOptions,
) {
  ctx.clearRect(0, 0, width, height);
  if (!opts.showBoxes) return;
  if (!boxes || boxes.length === 0) return;

  ctx.lineWidth = Math.max(2, Math.round(width / 600));
  ctx.font = `${Math.max(12, Math.round(width / 80))}px ui-sans-serif, system-ui, sans-serif`;
  ctx.textBaseline = "top";

  for (const box of boxes) {
    if (box.confidence < opts.minConfidence) continue;
    const [x1, y1, x2, y2] = box.bbox;
    const w = x2 - x1;
    const h = y2 - y1;
    const color = colorForTrack(box.trackId);
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.strokeRect(x1, y1, w, h);

    if (!opts.showLabels) continue;
    const label = `#${box.trackId} ${cocoLabel(box.classId)} ${(box.confidence * 100).toFixed(0)}%`;
    const padX = 4;
    const padY = 2;
    const metrics = ctx.measureText(label);
    const labelW = metrics.width + padX * 2;
    const labelH = parseInt(ctx.font, 10) + padY * 2;
    const ly = y1 - labelH < 0 ? y1 : y1 - labelH;
    ctx.fillRect(x1, ly, labelW, labelH);
    ctx.fillStyle = "white";
    ctx.fillText(label, x1 + padX, ly + padY);
  }
}

export function TrackingViewer({
  videoUrl,
  tracks,
}: {
  videoUrl: string;
  tracks: TracksIndex | undefined;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [dims, setDims] = useState<{ w: number; h: number } | null>(null);
  const [fps, setFps] = useState<number | null>(null);
  const showBoxes = useViewer((s) => s.showBoxes);
  const showLabels = useViewer((s) => s.showLabels);
  const minConfidence = useViewer((s) => s.minConfidence);

  // Match canvas internal resolution to video native resolution + estimate FPS
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    const onMeta = () => {
      setDims({ w: v.videoWidth, h: v.videoHeight });
      if (tracks && v.duration > 0 && tracks.maxFrame > 0) {
        setFps(tracks.maxFrame / v.duration);
      }
    };
    if (v.readyState >= 1) onMeta();
    v.addEventListener("loadedmetadata", onMeta);
    return () => v.removeEventListener("loadedmetadata", onMeta);
  }, [tracks]);

  // Drive canvas redraw from video frames (rVFC when available, rAF fallback)
  useEffect(() => {
    const v = videoRef.current as VideoWithRVFC | null;
    const c = canvasRef.current;
    if (!v || !c || !dims || !tracks || !fps) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;

    let stopped = false;
    let rvfcId: number | undefined;
    let rafId: number | undefined;

    const opts: DrawOptions = { showBoxes, showLabels, minConfidence };

    const render = () => {
      const time = v.currentTime;
      const frame = Math.max(1, Math.round(time * fps));
      drawFrame(ctx, tracks.byFrame.get(frame), dims.w, dims.h, opts);
    };

    const useRvfc = typeof v.requestVideoFrameCallback === "function";

    const rvfcTick: VideoFrameCallback = () => {
      if (stopped) return;
      render();
      rvfcId = v.requestVideoFrameCallback!(rvfcTick);
    };

    const rafTick = () => {
      if (stopped) return;
      render();
      rafId = requestAnimationFrame(rafTick);
    };

    render();
    if (useRvfc) rvfcId = v.requestVideoFrameCallback!(rvfcTick);
    else rafId = requestAnimationFrame(rafTick);

    return () => {
      stopped = true;
      if (rvfcId !== undefined && v.cancelVideoFrameCallback) {
        v.cancelVideoFrameCallback(rvfcId);
      }
      if (rafId !== undefined) cancelAnimationFrame(rafId);
    };
  }, [dims, tracks, fps, showBoxes, showLabels, minConfidence]);

  return (
    <div className="relative w-full overflow-hidden rounded-lg border bg-black">
      <video
        ref={videoRef}
        src={videoUrl}
        controls
        playsInline
        className="block w-full"
      />
      <canvas
        ref={canvasRef}
        width={dims?.w ?? 1280}
        height={dims?.h ?? 720}
        className="pointer-events-none absolute inset-0 h-full w-full"
      />
    </div>
  );
}
