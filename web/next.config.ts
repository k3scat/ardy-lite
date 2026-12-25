import type { NextConfig } from "next";

// `next build` writes a static page to out/, which ardy_lite.serve hosts. `next dev` proxies to it.
const dev = process.env.NODE_ENV === "development";
const config: NextConfig = dev
  ? { rewrites: async () => [{ source: "/api/:path*", destination: `${process.env.API ?? "http://localhost:8787"}/api/:path*` }] }
  : { output: "export" };

export default config;
