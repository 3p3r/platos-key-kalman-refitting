#!/bin/sh
# Run from anywhere. Only TeX sources, style files and pairs.pdf are needed.
set -eu
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for name in review named icml-review
do
    "${TT:-tectonic}" --outdir "$work" --keep-logs "$name.tex"
    if grep -E 'Missing character|Overfull|Citation .* undefined|undefined references|multiply defined' "$work/$name.log"
    then
        echo "Check layout and citations in $name before using this build." >&2
        exit 1
    fi
done
for name in review named icml-review
do
    cp "$work/$name.pdf" "$name.pdf"
done
