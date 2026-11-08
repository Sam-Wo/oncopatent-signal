import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import PatentView from "@/components/PatentView";

/**
 * Static mode (`output: "export"`) pre-renders one shell page per family listed in
 * public/data/points.json; the page then loads families/{id}.json in the browser.
 * For large datasets set STATIC_PATENT_PAGES=<n> to pre-render only the n highest-scored
 * families; the others are rendered client-side by the 404 fallback (app/not-found.tsx).
 * API mode renders on demand and fetches /api/families/{id}.
 */
export function generateStaticParams(): { id: string }[] {
  if (process.env.NEXT_PUBLIC_DATA_MODE !== "static") return [];
  const file = path.join(process.cwd(), "public", "data", "points.json");
  if (!fs.existsSync(file)) {
    throw new Error(
      "public/data/points.json not found. Run the export with `--set export.copy_to_web=true` before `npm run build:static`.",
    );
  }
  const pts: { id: string[]; score: (number | null)[] } = JSON.parse(fs.readFileSync(file, "utf8"));
  let ids = pts.id;
  const limit = Number(process.env.STATIC_PATENT_PAGES || 0);
  if (limit > 0 && limit < ids.length) {
    ids = ids
      .map((id, i) => [id, pts.score[i] ?? -1] as const)
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit)
      .map(([id]) => id);
  }
  return ids.map((id) => ({ id }));
}

export async function generateMetadata({ params }: { params: Promise<{ id: string }> }): Promise<Metadata> {
  const { id } = await params;
  return { title: `Patent family ${decodeURIComponent(id)}` };
}

export default async function Page({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <PatentView id={decodeURIComponent(id)} />;
}
