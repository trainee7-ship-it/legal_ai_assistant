import { build } from "esbuild";

await build({
  entryPoints: ["workspace.jsx"],
  bundle: true,
  minify: true,
  define: { "process.env.NODE_ENV": '"production"' },
  legalComments: "eof",
  outfile: "workspace.bundle.js",
});
