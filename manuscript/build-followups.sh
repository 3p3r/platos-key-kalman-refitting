#!/bin/sh
set -eu
if [ "$#" -eq 0 ]; then
    set -- signal-named signal-review book-named book-review
elif [ "$#" -eq 1 ] && { [ "$1" = signal ] || [ "$1" = book ]; }; then
    set -- "$1-named" "$1-review"
else
    echo "Usage: sh build-followups.sh [signal|book]" >&2
    exit 2
fi

cd "$(dirname "$0")"
export RAYON_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for name in "$@"
do
    "${TT:-tectonic}" --outdir "$work" --keep-logs "$name.tex"
    if grep -E 'Missing character|Overfull|Citation .* undefined|undefined references|multiply defined' "$work/$name.log"
    then
        echo "Check layout and citations in $name before using this build." >&2
        exit 1
    fi
done
for name in "$@"
do
    cp "$work/$name.pdf" "$name.pdf"
done
