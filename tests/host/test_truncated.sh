#!/bin/sh
# A half-downloaded model must fail to load cleanly.
set -e
f="$1"; t="$f.trunc"
head -c $(( $(stat -c %s "$f") - 100 )) "$f" > "$t"
if "$2" "$t" >/dev/null 2>&1; then echo "FAIL: truncated file loaded"; exit 1; fi
echo "PASS: truncated file rejected"
