// Browser libraries the page loads, copied from node_modules into ../static/vendor/
// (served by our own server instead of a third-party CDN). Versions: package.json.
import { copyFileSync, mkdirSync } from "node:fs";

const files = {
  "marked.min.js": "node_modules/marked/marked.min.js",
  "purify.min.js": "node_modules/dompurify/dist/purify.min.js",
};
mkdirSync("../static/vendor", { recursive: true });
for (const [name, src] of Object.entries(files)) {
  copyFileSync(src, `../static/vendor/${name}`);
  console.log(`static/vendor/${name} <- ${src}`);
}
