#!/bin/sh
# Bundles the libraries into web/app/vendor, which is committed, so building the
# app needs no npm. Run it after changing a version or an entry file.
set -eu
cd "$(dirname "$0")"
npm ci --no-audit --no-fund
out=../app/vendor
mkdir -p "$out"
bundle() {
  npx esbuild "$1" --bundle --format=esm --minify --target=safari17 --legal-comments=none \
    --banner:js="/* $2 Bundled by web/vendor/build.sh. */" --outfile="$out/$1"
}
bundle ui.js "Preact, @preact/signals (MIT) and htm (Apache-2.0)."
bundle editor.js "CodeMirror and Lezer, by Marijn Haverbeke and others (MIT)."
# The code font, cut down to what code and the lessons' formulas use.
for weight in 400 600; do
  pyftsubset "node_modules/@fontsource/iosevka/files/iosevka-latin-$weight-normal.woff2" \
    --unicodes-file=mono-characters.txt --layout-features='' --flavor=woff2 \
    --output-file="$out/mono-$weight.woff2"
done
cp node_modules/@fontsource/iosevka/LICENSE "$out/mono-LICENSE.txt"
ls -l "$out"
