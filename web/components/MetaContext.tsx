"use client";

import { createContext, useContext, useEffect, useState } from "react";
import { getMeta } from "@/lib/data";
import type { Meta } from "@/lib/types";

interface MetaState {
  meta: Meta | null;
  error: Error | null;
}

const Ctx = createContext<MetaState>({ meta: null, error: null });

export function MetaProvider({ children }: { children: React.ReactNode }) {
  const [state, setState] = useState<MetaState>({ meta: null, error: null });
  useEffect(() => {
    getMeta().then(
      (meta) => setState({ meta, error: null }),
      (error: Error) => setState({ meta: null, error }),
    );
  }, []);
  return <Ctx.Provider value={state}>{children}</Ctx.Provider>;
}

export const useMeta = () => useContext(Ctx);

/** Whether outbound links to real registries should be rendered (only for the real dataset). */
export function useIsReal() {
  return useContext(Ctx).meta?.dataset === "real";
}
