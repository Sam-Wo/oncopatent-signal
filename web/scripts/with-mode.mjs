// Cross-platform `NEXT_PUBLIC_DATA_MODE=<mode> next <cmd>` without a cross-env dependency.
//   node scripts/with-mode.mjs static next build
// An explicitly exported NEXT_PUBLIC_DATA_MODE wins over the script default.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";

const [mode, bin, ...args] = process.argv.slice(2);
if (!["api", "static"].includes(mode) || !bin) {
  console.error("usage: node scripts/with-mode.mjs <api|static> next <command> [...args]");
  process.exit(2);
}
const env = { ...process.env, NEXT_PUBLIC_DATA_MODE: process.env.NEXT_PUBLIC_DATA_MODE || mode };
const require = createRequire(import.meta.url);
const nextBin = require.resolve("next/dist/bin/next");
console.log(`[oncopatent] NEXT_PUBLIC_DATA_MODE=${env.NEXT_PUBLIC_DATA_MODE}`);
const child = spawn(process.execPath, [nextBin, ...args], { stdio: "inherit", env });
child.on("exit", (code) => process.exit(code ?? 1));
