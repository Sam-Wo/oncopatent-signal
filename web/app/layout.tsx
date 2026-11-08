import type { Metadata, Viewport } from "next";
import "./globals.css";
import { MetaProvider } from "@/components/MetaContext";
import { DataBanner, SiteFooter, SiteHeader } from "@/components/Shell";

export const metadata: Metadata = {
  title: { default: "OncoPatent Signal", template: "%s · OncoPatent Signal" },
  description:
    "Which oncology patents turn into real drug programs, and where is the field heading? An explorable map of oncology patent families with development-likelihood scores.",
};

export const viewport: Viewport = { width: "device-width", initialScale: 1, themeColor: "#ffffff" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <MetaProvider>
          <div className="app">
            <SiteHeader />
            <DataBanner />
            <main>{children}</main>
            <SiteFooter />
          </div>
        </MetaProvider>
      </body>
    </html>
  );
}
