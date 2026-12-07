#!/usr/bin/env bash
# Run from the repository root. Each invocation uses one core and independent streams.
set -euo pipefail
b=$1; dest=$2; workers=$3; study=$4
mkdir -p "$dest"
export b dest
case "$study" in
  mpemba)
    for a in 5 1.5; do for seed in $(seq 731 780); do echo "$a 48 $seed"; done; done |
      xargs -n3 -P "$workers" bash -c '"$b/magicq_mpemba" 48 "$1" 20 "$2" "$3" > "$dest/li-$1-$2-$3.csv"' _
    for a in 5 1.5; do for seed in 731 732 733 734; do for cap in 24 72;do echo "$a $cap $seed";done;done;done |
      xargs -n3 -P "$workers" bash -c '"$b/magicq_mpemba" 48 "$1" 20 "$2" "$3" > "$dest/check-$1-$2-$3.csv"' _
    ;;
  ising)
    for h in 0 .2 .4 .6 .8 .9 .92 .94 .96 .98 1 1.02 1.04 1.06 1.08 1.1 1.2 1.4 1.6 1.8 2 2.2 2.4 2.6 2.8 3 3.2; do echo "$h"; done |
      awk '{print $1, 8100+NR}' |
      xargs -n2 -P "$workers" bash -c '"$b/magicq_ising" 20 "$1" 1000000 "$2" > "$dest/ising-$2.csv"' _
    ;;
  diffusion)
    seq 4100 4179 | xargs -n1 -P "$workers" bash -c '"$b/magicq_diffusion" 16 65535 "$1" > "$dest/xiao16-$1.csv"' _
    ;;
  odd)
    seq 4100 4179 | xargs -n1 -P "$workers" bash -c '"$b/magicq_diffusion" 16 65535 "$1" odd-sublayers > "$dest/odd-$1.csv"' _
    ;;
  open)
    seq 4100 4179 | xargs -n1 -P "$workers" bash -c '"$b/magicq_diffusion" 16 65535 "$1" open-sublayers > "$dest/open-$1.csv"' _
    ;;
  *) echo "choose mpemba, ising, diffusion, odd, or open" >&2; exit 2;;
esac
