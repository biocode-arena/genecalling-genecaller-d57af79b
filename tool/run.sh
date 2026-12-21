#!/bin/sh
# Usage: run.sh <genome.fna> <out.gff3> <threads>
# The caller is single-threaded and deterministic; the thread count is
# accepted for interface compatibility and otherwise ignored.
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$SCRIPT_DIR/genecaller.py" "$1" "$2" "${3:-1}"
