import type { NextConfig } from "next";
import fs from "node:fs";
import path from "node:path";

/**
 * Two data modes (see README):
 *   api     - the browser fetches the FastAPI backend (NEXT_PUBLIC_API_URL)
 *   static  - the browser fetches /data/*.json written by the export stage; `next build` emits a static site (out/)
 */
const mode = process.env.NEXT_PUBLIC_DATA_MODE === "static" ? "static" : "api";
const basePath = (process.env.NEXT_PUBLIC_BASE_PATH || "").replace(/\/$/, "");

/** web.disclaimer from ../config.yaml, so the footer text never drifts from the pipeline config. */
function readDisclaimer(): string {
  try {
    const lines = fs.readFileSync(path.join(__dirname, "..", "config.yaml"), "utf8").split(/\r?\n/);
    const i = lines.findIndex((l) => /^\s+disclaimer:/.test(l));
    if (i < 0) return "";
    const indent = lines[i].search(/\S/);
    const inline = lines[i].split("disclaimer:")[1].trim();
    if (inline && !/^[>|]/.test(inline)) return inline.replace(/^["']|["']$/g, "");
    const out: string[] = [];
    for (const l of lines.slice(i + 1)) {
      if (l.trim() && l.search(/\S/) <= indent) break;
      out.push(l.trim());
    }
    return out.filter(Boolean).join(" ");
  } catch {
    // config not available (e.g. web/ deployed on its own): the footer falls back to meta.disclaimer at runtime
    return "";
  }
}

const nextConfig: NextConfig = {
  reactStrictMode: true,
  devIndicators: false,
  // do not generate AGENTS.md in web/
  agentRules: false,
  output: mode === "static" ? "export" : undefined,
  trailingSlash: mode === "static",
  basePath: basePath || undefined,
  images: { unoptimized: true },
  // pin the workspace root to web/ (a stray lockfile higher up would otherwise be picked)
  turbopack: { root: __dirname },
  outputFileTracingRoot: __dirname,
  env: {
    NEXT_PUBLIC_DATA_MODE: mode,
    NEXT_PUBLIC_BASE_PATH: basePath,
    NEXT_PUBLIC_DISCLAIMER: process.env.NEXT_PUBLIC_DISCLAIMER || readDisclaimer(),
  },
};

export default nextConfig;
