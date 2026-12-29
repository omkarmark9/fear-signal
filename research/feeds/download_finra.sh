#!/bin/bash
# FINRA's daily off-exchange short-volume files, the source of Quiver's get_dark_pool. Usage: download_finra.sh <work dir>
set -u; mkdir -p "$1/finra"; : > "$1/urls.cfg"; d=2023-01-03
while [[ "$d" < 2026-11-28 ]]; do
  if [ "$(date -d "$d" +%u)" -le 5 ]; then n=$(date -d "$d" +%Y%m%d); printf 'url = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol%s.txt"\noutput = "%s/finra/%s.txt"\n' "$n" "$1" "$n" >> "$1/urls.cfg"; fi
  d=$(date -I -d "$d + 1 day")
done
curl -s -f -Z --parallel-max 24 --retry 2 -K "$1/urls.cfg" || true   # holidays have no file
ls "$1/finra" | wc -l
