import { cpSync } from "node:fs";

const standalone = new URL("../.next/standalone/", import.meta.url);
cpSync(new URL("../.next/static/", import.meta.url), new URL(".next/static/", standalone), { recursive: true });
process.env.HOSTNAME = process.env.MODELFORGE_FRONTEND_HOST || "127.0.0.1";
await import(new URL("server.js", standalone));
