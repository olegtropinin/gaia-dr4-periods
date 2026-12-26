#!/bin/bash
# fetch_dr4.sh <SsoObservation|SsoSource> <out dir> <parallel>: resumable download with MD5 check
set -uo pipefail
T=$1; O=$2; P=$3; export T O
one() { sum=$1; p=${2#./}; f=$O/$(basename "$p")
  for try in 1 2 3 4 5; do
    [ -f "$f" ] && [ "$(md5 -q "$f")" = "$sum" ] && { echo "ok $f"; return 0; }
    curl -sfL -C - --retry 3 -o "$f.part" "https://cdn.gea.esac.esa.int/Gaia/gdr4/Solar_system/$T/$p"
    if [ -f "$f.part" ]; then [ "$(md5 -q "$f.part")" = "$sum" ] && mv "$f.part" "$f" || { [ $try -ge 3 ] && rm -f "$f.part"; }; fi
  done; echo "FAIL $f"; return 1; }
export -f one
xargs -P "$P" -L 1 bash -c 'one "$0" "$1"' < "$O/MD5"
