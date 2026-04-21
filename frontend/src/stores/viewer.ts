import { create } from "zustand";
import { persist } from "zustand/middleware";

interface ViewerState {
  showBoxes: boolean;
  showLabels: boolean;
  minConfidence: number; // 0.0 - 1.0
  setShowBoxes: (v: boolean) => void;
  setShowLabels: (v: boolean) => void;
  setMinConfidence: (v: number) => void;
}

export const useViewer = create<ViewerState>()(
  persist(
    (set) => ({
      showBoxes: true,
      showLabels: true,
      minConfidence: 0,
      setShowBoxes: (v) => set({ showBoxes: v }),
      setShowLabels: (v) => set({ showLabels: v }),
      setMinConfidence: (v) => set({ minConfidence: v }),
    }),
    { name: "viewer-settings" },
  ),
);
