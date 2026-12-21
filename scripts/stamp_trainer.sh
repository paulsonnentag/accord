#!/usr/bin/env bash
# Give trainer/index.html versioned links to app.js and style.css (content hash),
# so browsers never combine a new page with an old cached script.
set -euo pipefail
cd "$(dirname "$0")/../trainer"
V=$(cat app.js style.css layout.json | sha1sum | cut -c1-10)
sed -i -E "s#(app\.js|style\.css)(\?v=[0-9a-f]+)?\"#\1?v=$V\"#g; s#window\.TRAINER_VERSION = \"[0-9a-f]*\"#window.TRAINER_VERSION = \"$V\"#" index.html
grep -q TRAINER_VERSION index.html || sed -i "s#<script src=\"app.js#<script>window.TRAINER_VERSION = \"$V\";</script>\n<script src=\"app.js#" index.html
echo "trainer version $V"
