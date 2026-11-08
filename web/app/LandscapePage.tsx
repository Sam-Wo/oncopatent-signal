"use client";

import { useSearchParams } from "next/navigation";
import MapExplorer from "@/components/MapExplorer";
import type { ColorBy } from "@/components/DeckMap";
import { useMeta } from "@/components/MetaContext";
import { fmtInt } from "@/lib/format";

export default function LandscapePage() {
  const sp = useSearchParams();
  const { meta } = useMeta();
  const cluster = sp.get("cluster");
  const color = sp.get("color");
  const init = {
    q: sp.get("q") ?? undefined,
    cluster: cluster !== null && cluster !== "" && !Number.isNaN(Number(cluster)) ? Number(cluster) : null,
    modality: sp.get("modality")?.split(",").filter(Boolean),
    colorBy: (["cluster", "modality", "score"].includes(color ?? "") ? color : "cluster") as ColorBy,
  };
  return (
    <MapExplorer
      init={init}
      syncUrl
      title="Oncology patent landscape"
      lede={
        meta ? (
          <>
            {fmtInt(meta.counts.mapped)} patent families placed by text similarity of title and abstract, grouped into{" "}
            {meta.counts.clusters} clusters. Priority years {meta.year_range?.[0]}–{meta.year_range?.[1]}.
          </>
        ) : (
          "Patent families placed by text similarity, grouped into clusters."
        )
      }
    />
  );
}
