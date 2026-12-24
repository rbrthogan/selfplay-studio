// Vendored files keep the browser workspace and the classic dashboard usable offline.
import { copyFile } from "node:fs/promises";
import { build } from "esbuild";

const target = "../../src/selfplay/dashboard/static";
await build({
  entryPoints: ["renderer-base.js"],
  bundle: true,
  format: "esm",
  minify: true,
  legalComments: "inline",
  outfile: target + "/studio-three.js",
});
await Promise.all([
  copyFile("node_modules/three/LICENSE", target + "/Three-LICENSE.txt"),
  copyFile("node_modules/apexcharts/dist/apexcharts.min.js", target + "/apexcharts.min.js"),
  copyFile("node_modules/apexcharts/LICENSE", target + "/ApexCharts-LICENSE.txt"),
]);
