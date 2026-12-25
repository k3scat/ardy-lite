import type { Metadata, Viewport } from "next";
import { Figtree } from "next/font/google";
import type { ReactNode } from "react";
import "./globals.css";

const figtree = Figtree({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "ARDY text encoders, side by side",
  description: "The same prompt and the same noise through two text encoders.",
};
export const viewport: Viewport = { themeColor: "#0c1424" };

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className={figtree.className}>{children}</body>
    </html>
  );
}
