"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Cluster, Points } from "@/lib/types";
import { clusterColor, hexToRgba, MISSING, modalityColor, NOISE, seqColor } from "@/lib/colors";

export type ColorBy = "cluster" | "modality" | "score";

export interface DeckMapProps {
  points: Points;
  /** indices into `points` that pass the filters */
  visible: number[];
  /** family ids to emphasise (search hits); null = no emphasis */
  highlight: Set<string> | null;
  colorBy: ColorBy;
  scoreDomain: [number, number];
  clusters: Cluster[];
  showLabels: boolean;
  scrollZoom?: boolean;
  onHover: (i: number | null, x: number, y: number) => void;
  onClick: (i: number) => void;
  onClusterClick?: (clusterId: number) => void;
}

interface ViewState {
  target: [number, number, number];
  zoom: number;
}

type DeckModules = {
  core: typeof import("@deck.gl/core");
  layers: typeof import("@deck.gl/layers");
};

function fitView(points: Points, w: number, h: number): ViewState {
  const [x0, x1] = points.bounds.x;
  const [y0, y1] = points.bounds.y;
  const dx = Math.max(1e-6, x1 - x0);
  const dy = Math.max(1e-6, y1 - y0);
  const scale = Math.min(w / dx, h / dy) * 0.88;
  return { target: [(x0 + x1) / 2, (y0 + y1) / 2, 0], zoom: Math.log2(Math.max(scale, 1e-6)) };
}

export default function DeckMap(props: DeckMapProps) {
  const { points, visible, highlight, colorBy, scoreDomain, clusters, showLabels, scrollZoom = true } = props;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const deckRef = useRef<InstanceType<DeckModules["core"]["Deck"]> | null>(null);
  const modsRef = useRef<DeckModules | null>(null);
  const baseZoom = useRef(0);
  const [ready, setReady] = useState(false);
  const [zoom, setZoom] = useState(0);
  const viewRef = useRef<ViewState | null>(null);
  const cb = useRef(props);
  cb.current = props;

  // Per-point RGBA, recomputed only when the colouring or the emphasis changes.
  const colors = useMemo(() => {
    const n = points.n;
    const out = new Uint8Array(n * 4);
    const [lo, hi] = scoreDomain;
    for (let i = 0; i < n; i++) {
      let c;
      if (colorBy === "cluster") c = points.cluster[i] < 0 ? NOISE : hexToRgba(clusterColor(points.cluster[i]), 225);
      else if (colorBy === "modality") c = hexToRgba(modalityColor(points.dict.modality[points.modality[i]]), 225);
      else {
        const s = points.score[i];
        c = s === null ? MISSING : seqColor((s - lo) / Math.max(1e-6, hi - lo));
        if (s !== null) c[3] = 235;
      }
      if (highlight && !highlight.has(points.id[i])) c = [c[0], c[1], c[2], 38];
      out.set(c, i * 4);
    }
    return out;
  }, [points, colorBy, scoreDomain, highlight]);

  const hiIdx = useMemo(() => {
    if (!highlight) return [];
    const vis = new Set(visible);
    const out: number[] = [];
    for (let i = 0; i < points.n; i++) if (highlight.has(points.id[i]) && vis.has(i)) out.push(i);
    return out;
  }, [highlight, points, visible]);

  const buildLayers = useCallback(() => {
    const mods = modsRef.current;
    if (!mods) return [];
    const { ScatterplotLayer, TextLayer } = mods.layers;
    const radiusScale = Math.min(3.2, Math.max(0.8, Math.pow(1.3, zoom - baseZoom.current)));
    const layers: unknown[] = [
      new ScatterplotLayer<number>({
        id: "families",
        data: visible,
        getPosition: (i: number) => [points.x[i], points.y[i]],
        getFillColor: (i: number) => colors.subarray(i * 4, i * 4 + 4) as unknown as [number, number, number, number],
        getRadius: 3.1,
        radiusUnits: "pixels",
        radiusScale,
        stroked: true,
        getLineColor: [255, 255, 255, highlight ? 60 : 200],
        lineWidthUnits: "pixels",
        getLineWidth: 0.6,
        pickable: true,
        autoHighlight: true,
        highlightColor: [22, 24, 29, 255],
        updateTriggers: { getFillColor: [colors], getLineColor: [!!highlight] },
      }),
    ];
    if (hiIdx.length) {
      layers.push(
        new ScatterplotLayer<number>({
          id: "highlight",
          data: hiIdx,
          getPosition: (i: number) => [points.x[i], points.y[i]],
          getFillColor: (i: number) => {
            const c = colors.subarray(i * 4, i * 4 + 4);
            return [c[0], c[1], c[2], 255];
          },
          getRadius: 4.6,
          radiusUnits: "pixels",
          radiusScale,
          stroked: true,
          getLineColor: [22, 24, 29, 230],
          lineWidthUnits: "pixels",
          getLineWidth: 1.4,
          pickable: true,
          autoHighlight: true,
          highlightColor: [22, 24, 29, 255],
          updateTriggers: { getFillColor: [colors] },
        }),
      );
    }
    if (showLabels) {
      const labelled = declutterLabels(
        clusters.filter((c) => c.centroid && c.cluster_id >= 0),
        Math.pow(2, zoom),
      );
      layers.push(
        new TextLayer<Cluster>({
          id: "cluster-labels",
          data: labelled,
          getPosition: (c: Cluster) => [c.centroid![0], c.centroid![1]],
          getText: (c: Cluster) => shortLabel(c.label),
          getSize: 12,
          sizeUnits: "pixels",
          getColor: [22, 24, 29, 240],
          fontFamily: 'system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif',
          fontWeight: 600,
          characterSet: "auto",
          maxWidth: 13,
          wordBreak: "break-word",
          lineHeight: 1.15,
          background: true,
          getBackgroundColor: [255, 255, 255, 222],
          backgroundPadding: [6, 3, 6, 3],
          backgroundBorderRadius: 4,
          getBorderColor: [22, 24, 29, 36],
          getBorderWidth: 1,
          pickable: !!cb.current.onClusterClick,
          fontSettings: { sdf: true, buffer: 4 },
        }),
      );
    }
    return layers;
  }, [visible, points, colors, hiIdx, showLabels, clusters, zoom, highlight]);

  // create the Deck once (lazy import keeps deck.gl out of the server bundle)
  useEffect(() => {
    let disposed = false;
    (async () => {
      const [core, layers] = await Promise.all([import("@deck.gl/core"), import("@deck.gl/layers")]);
      if (disposed || !canvasRef.current || !wrapRef.current) return;
      modsRef.current = { core, layers };
      const w = wrapRef.current.clientWidth || 800;
      const h = wrapRef.current.clientHeight || 600;
      const vs = fitView(points, w, h);
      baseZoom.current = vs.zoom;
      viewRef.current = vs;
      setZoom(vs.zoom);
      deckRef.current = new core.Deck({
        canvas: canvasRef.current,
        views: new core.OrthographicView({ id: "map", flipY: false }),
        initialViewState: vs,
        controller: { scrollZoom, doubleClickZoom: true, dragRotate: false, inertia: 250 },
        layers: [],
        getCursor: ({ isHovering, isDragging }) => (isDragging ? "grabbing" : isHovering ? "pointer" : "grab"),
        onViewStateChange: ({ viewState }) => {
          const v = viewState as unknown as ViewState;
          viewRef.current = v;
          setZoom(v.zoom);
          return viewState;
        },
        onHover: (info) => {
          if (info.layer?.id === "families" || info.layer?.id === "highlight") {
            const i = info.object as number;
            cb.current.onHover(typeof i === "number" ? i : null, info.x, info.y);
          } else cb.current.onHover(null, 0, 0);
        },
        onClick: (info) => {
          if ((info.layer?.id === "families" || info.layer?.id === "highlight") && typeof info.object === "number") {
            cb.current.onClick(info.object as number);
          } else if (info.layer?.id === "cluster-labels" && info.object) {
            cb.current.onClusterClick?.((info.object as Cluster).cluster_id);
          }
        },
      });
      setReady(true);
    })();
    return () => {
      disposed = true;
      deckRef.current?.finalize();
      deckRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (ready && deckRef.current) deckRef.current.setProps({ layers: buildLayers() as never[] });
  }, [ready, buildLayers]);

  const zoomBy = (dz: number | "reset") => {
    const d = deckRef.current;
    const wrap = wrapRef.current;
    if (!d || !wrap || !modsRef.current) return;
    const cur = viewRef.current ?? fitView(points, wrap.clientWidth, wrap.clientHeight);
    const next =
      dz === "reset" ? fitView(points, wrap.clientWidth, wrap.clientHeight) : { ...cur, zoom: cur.zoom + dz };
    viewRef.current = next;
    setZoom(next.zoom);
    d.setProps({
      initialViewState: { ...next, transitionDuration: 300, transitionInterpolator: new modsRef.current.core.LinearInterpolator(["target", "zoom"]) } as never,
    });
  };

  return (
    <div ref={wrapRef} className="map-wrap" style={{ width: "100%", height: "100%" }}>
      <canvas ref={canvasRef} aria-label="Patent landscape map" role="img" />
      <div className="map-overlay br" style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        <button className="btn small" onClick={() => zoomBy(0.6)} aria-label="Zoom in" title="Zoom in">
          +
        </button>
        <button className="btn small" onClick={() => zoomBy(-0.6)} aria-label="Zoom out" title="Zoom out">
          −
        </button>
        <button className="btn small" onClick={() => zoomBy("reset")} aria-label="Reset view" title="Reset view">
          ⤢
        </button>
      </div>
    </div>
  );
}

/** Map labels drop the parenthetical keywords; the legend and tooltips keep the full label. */
export function shortLabel(label: string): string {
  return label.replace(/\s*\([^)]*\)\s*/g, " ").replace(/\s+—.*$/, "").trim();
}

/**
 * Greedy label placement: biggest clusters first, skip any label whose estimated screen box
 * overlaps one already placed. Re-runs on zoom, so zooming in reveals more labels.
 */
export function declutterLabels(clusters: Cluster[], pxPerUnit: number): Cluster[] {
  const CHAR_PX = 7, LINE_PX = 15, MAX_W = 13 * 12, PAD = 6;
  const placed: [number, number, number, number][] = [];
  const out: Cluster[] = [];
  for (const c of [...clusters].sort((a, b) => (b.size ?? 0) - (a.size ?? 0))) {
    const text = shortLabel(c.label);
    const w = Math.min(text.length * CHAR_PX, MAX_W) + 2 * PAD;
    const h = Math.ceil((text.length * CHAR_PX) / MAX_W) * LINE_PX + PAD;
    const x = c.centroid![0] * pxPerUnit, y = c.centroid![1] * pxPerUnit;
    const box: [number, number, number, number] = [x - w / 2, y - h / 2, x + w / 2, y + h / 2];
    if (placed.some((b) => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
    placed.push(box);
    out.push(c);
  }
  return out;
}
