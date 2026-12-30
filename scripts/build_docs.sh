#!/usr/bin/env bash
# Rebuild the diagram and the one-page PDF. Needs graphviz, pandoc and Chrome.
set -euo pipefail
dot -Tpng -Gdpi=130 docs/architecture.dot -o docs/architecture.png
body=$(pandoc docs/decision-note.md -t html | sed '/<colgroup>/,/<\/colgroup>/d')
page=$(mktemp --suffix=.html)
printf '<!doctype html><meta charset="utf-8"><title>Technical decision note</title><style>%s</style>%s' "$(cat docs/note.css)" "$body" > "$page"
google-chrome --headless --no-sandbox --no-pdf-header-footer --print-to-pdf=docs/decision-note.pdf "$page"
