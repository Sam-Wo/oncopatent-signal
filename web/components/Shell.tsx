"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef } from "react";
import { BUILD_DISCLAIMER, DATA_MODE } from "@/lib/data";
import { fmtInt } from "@/lib/format";
import { useMeta } from "./MetaContext";

const NAV = [
  { href: "/", label: "Landscape" },
  { href: "/emerging", label: "Emerging fields" },
  { href: "/whitespace", label: "White space" },
  { href: "/adc", label: "ADC showcase" },
  { href: "/about", label: "About" },
];

function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 24 24" aria-hidden="true">
      <rect x="0.5" y="0.5" width="23" height="23" rx="6" fill="#16181d" />
      <circle cx="7.5" cy="15.5" r="2" fill="#6da7ec" />
      <circle cx="11.5" cy="9" r="2" fill="#eb6834" />
      <circle cx="16.5" cy="13" r="2" fill="#1baf7a" />
      <path d="M5 19.2 C 9 17, 13 9, 19.5 6" stroke="#fff" strokeWidth="1.4" fill="none" strokeLinecap="round" />
    </svg>
  );
}

export function SiteHeader() {
  const path = usePathname() || "/";
  const { meta } = useMeta();
  const active = (href: string) => (href === "/" ? path === "/" : path.startsWith(href));
  return (
    <header className="header">
      <Link href="/" className="brand" aria-label="OncoPatent Signal home">
        <BrandMark />
        <span>
          OncoPatent Signal <small>oncology patent intelligence</small>
        </span>
      </Link>
      <nav className="nav" aria-label="Main">
        {NAV.map((n) => (
          <Link key={n.href} href={n.href} className={active(n.href) ? "active" : undefined}>
            {n.label}
          </Link>
        ))}
      </nav>
      <div className="header-right">
        {meta && (
          <span className="pill hide-sm" title={`Data as of ${meta.as_of}; label window ${meta.window_years} years`}>
            <span className={`dot${meta.dataset === "real" ? "" : " warn"}`} />
            {meta.dataset} · {fmtInt(meta.counts.families)} families · {meta.window_years}-yr window
          </span>
        )}
      </div>
    </header>
  );
}

/** Prominent banner whenever the data are not the real dataset. Publishes its height as --banner-h. */
export function DataBanner() {
  const { meta } = useMeta();
  const ref = useRef<HTMLDivElement>(null);
  const show = !!meta && meta.dataset !== "real";
  useEffect(() => {
    const root = document.documentElement;
    if (!show || !ref.current) {
      root.style.setProperty("--banner-h", "0px");
      return;
    }
    const el = ref.current;
    const ro = new ResizeObserver(() => root.style.setProperty("--banner-h", `${el.offsetHeight}px`));
    ro.observe(el);
    return () => ro.disconnect();
  }, [show]);
  if (!show) return null;
  return (
    <div className="banner" ref={ref} role="status">
      <strong>SYNTHETIC DATA</strong>
      <span>
        Dataset <b>{meta!.dataset}</b>: companies, patents, trials and filings shown here are generated and fictional.
        Do not draw conclusions about real programs.
      </span>
    </div>
  );
}

export function SiteFooter() {
  const { meta } = useMeta();
  const text = meta?.disclaimer || BUILD_DISCLAIMER;
  return (
    <footer className="footer">
      <div className="footer-inner">
        <p className="disclaimer">
          <b>Disclaimer.</b> {text}
        </p>
        <p>
          {meta ? (
            <>
              Data as of {meta.as_of} · export {meta.generated_at.slice(0, 10)} · mode {DATA_MODE}
            </>
          ) : (
            <>mode {DATA_MODE}</>
          )}
        </p>
      </div>
    </footer>
  );
}
