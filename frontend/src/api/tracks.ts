import { useQuery } from "@tanstack/react-query";

export interface TrackPoint {
  frame_number: number;
  frame_time: number;
  bbox: [number, number, number, number];
  center: [number, number];
  area: number;
  confidence: number;
  class_id: number;
}

export interface TracksPayload {
  metadata: {
    total_tracks: number;
    source: string;
    model: string;
    export_time: string;
    config?: unknown;
  };
  summary: {
    track_statistics: {
      count: number;
      avg_length: number;
      max_length: number;
      min_length: number;
    };
    detection_statistics: {
      total_detections: number;
      avg_confidence: number;
      class_distribution: Record<string, number>;
    };
  };
  tracks: Record<string, TrackPoint[]>;
}

export interface FrameBox {
  trackId: number;
  bbox: [number, number, number, number];
  classId: number;
  confidence: number;
}

export interface TracksIndex {
  byFrame: Map<number, FrameBox[]>;
  maxFrame: number;
  minFrame: number;
  summary: TracksPayload["summary"];
  metadata: TracksPayload["metadata"];
}

function buildIndex(payload: TracksPayload): TracksIndex {
  const byFrame = new Map<number, FrameBox[]>();
  let maxFrame = 0;
  let minFrame = Number.POSITIVE_INFINITY;

  for (const [tidStr, points] of Object.entries(payload.tracks)) {
    const trackId = Number(tidStr);
    for (const p of points) {
      const list = byFrame.get(p.frame_number);
      const box: FrameBox = {
        trackId,
        bbox: p.bbox,
        classId: p.class_id,
        confidence: p.confidence,
      };
      if (list) list.push(box);
      else byFrame.set(p.frame_number, [box]);
      if (p.frame_number > maxFrame) maxFrame = p.frame_number;
      if (p.frame_number < minFrame) minFrame = p.frame_number;
    }
  }
  if (minFrame === Number.POSITIVE_INFINITY) minFrame = 0;

  return {
    byFrame,
    maxFrame,
    minFrame,
    summary: payload.summary,
    metadata: payload.metadata,
  };
}

export function useTracks(jobId: string | undefined) {
  return useQuery({
    queryKey: ["tracks", jobId],
    enabled: !!jobId,
    queryFn: async () => {
      const res = await fetch(`/api/jobs/${jobId}/tracks`);
      if (!res.ok) throw new Error(`failed to fetch tracks: ${res.status}`);
      const payload = (await res.json()) as TracksPayload;
      return buildIndex(payload);
    },
    staleTime: Infinity,
  });
}
