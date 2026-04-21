import { create } from "zustand";

interface SelectionState {
  selectedJobId: string | null;
  select: (id: string) => void;
  clear: () => void;
}

export const useSelection = create<SelectionState>((set) => ({
  selectedJobId: null,
  select: (id) => set({ selectedJobId: id }),
  clear: () => set({ selectedJobId: null }),
}));
