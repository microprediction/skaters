#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v tectonic >/dev/null 2>&1; then
    echo "Tectonic is required: https://tectonic-typesetting.github.io/" >&2
    exit 1
fi

tectonic relative-loss.tex
