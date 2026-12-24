const esbuild = require("esbuild");
esbuild.buildSync({
  entryPoints: ["src/app.jsx"],
  bundle: true,
  minify: true,
  outfile: "dist/app.js",
  define: { "process.env.NODE_ENV": '"production"' },
});
require("fs").copyFileSync("src/index.html", "dist/index.html");
