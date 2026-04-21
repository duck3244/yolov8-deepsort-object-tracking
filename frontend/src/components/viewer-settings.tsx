import { Card, CardContent } from "@/components/ui/card";
import { useViewer } from "@/stores/viewer";

export function ViewerSettings() {
  const {
    showBoxes,
    showLabels,
    minConfidence,
    setShowBoxes,
    setShowLabels,
    setMinConfidence,
  } = useViewer();

  return (
    <Card>
      <CardContent className="flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:gap-6">
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            checked={showBoxes}
            onChange={(e) => setShowBoxes(e.target.checked)}
            className="h-4 w-4 rounded border-input"
          />
          박스 표시
        </label>
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            checked={showLabels}
            onChange={(e) => setShowLabels(e.target.checked)}
            className="h-4 w-4 rounded border-input"
            disabled={!showBoxes}
          />
          라벨 표시
        </label>
        <label className="flex flex-1 items-center gap-3 text-sm">
          <span className="whitespace-nowrap">
            최소 신뢰도 {Math.round(minConfidence * 100)}%
          </span>
          <input
            type="range"
            min={0}
            max={100}
            value={Math.round(minConfidence * 100)}
            onChange={(e) => setMinConfidence(Number(e.target.value) / 100)}
            className="flex-1 accent-primary"
          />
        </label>
      </CardContent>
    </Card>
  );
}
