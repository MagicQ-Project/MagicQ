#!/usr/bin/env bash
# Independent processes occupy one core each. Commands print raw rows for each trajectory.
set -euo pipefail
b=$1; dest=$2; workers=$3; study=$4
mkdir -p "$dest"
export b dest
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run_rings() {
    for i in $(seq 0 35); do awk -v i="$i" 'BEGIN{printf "14 %.1f 10000 32 1e-12 %d\n",i/10,9400+i}'; done |
      xargs -n6 -P "$workers" bash -c '"$b/magicq_mps_magic" ising "$@" > "$dest/tn-ground-$1-$2-$4.csv"' _
    for h in .5 .8 .9 1 1.1 1.2 1.5 2; do
      echo "18 $h 12000 48 1e-13 9471"
    done | xargs -n6 -P "$workers" bash -c '"$b/magicq_mps_magic" ising "$@" > "$dest/tn-ground-$1-$2-$4.csv"' _
}
case "$study" in
  rings) run_rings ;;
  tn)
    run_rings
    for n in 10 60 80; do
      for i in $(seq 0 16); do awk -v i="$i" -v n="$n" 'BEGIN{printf "%d %.6f %d %d 1e-14 9029 %d\n",n,i/32,(n==80?20000:10000),(n==80?128:64),(n==80?96:n)}'; done
    done | xargs -n7 -P "$workers" bash -c '"$b/magicq_mps_magic" phase "$@" > "$dest/tn-phase-$1-$2.csv"' _
    ;;
  edge)
    # Larger system/depth. Short-range data at 50 geometries. The long-range case costs more.
    for seed in $(seq 731 780); do echo "52 5 24 256 $seed 1e-14"; done
    ;;
  edge-long)
    for seed in $(seq 731 742); do echo "52 1.5 24 96 $seed 1e-14"; done
    ;;
  edge-check)
    for seed in $(seq 731 738); do
      echo "48 1.5 12 96 $seed 1e-14"
      echo "48 1.5 12 128 $seed 1e-14"
      echo "48 5 20 1200 $seed 1e-14"
    done
    for seed in 731 732; do echo "48 1.5 4 1200 $seed 1e-14"; done
    ;;
  gaussian)
    for n in 28 32; do
      for h in 0 .2 .4 .6 .8 .9 .92 .94 .96 .98 1 1.02 1.04 1.06 1.08 1.1 1.2 1.4 1.6 1.8 2 2.2 2.4 2.6 2.8 3 3.2; do echo "$n $h"; done
    done | awk '{print $1,$2,2000000,9500+NR}' |
      xargs -n4 -P "$workers" bash -c '"$b/magicq_ising" "$@" > "$dest/gaussian-$1-$2.csv"' _
    ;;
  shallow)
    for n in 16 24 32 64; do for seed in $(seq 4100 4179); do echo "$n $seed"; done; done |
      xargs -n2 -P "$workers" bash -c '"$b/magicq_shallow_magic" "$@" > "$dest/shallow-$1-$2.csv"' _
    ;;
  replica)
    for i in $(seq 0 16); do awk -v i="$i" 'BEGIN{printf "12 %.2f\n",.4+i/20}'; done |
      xargs -n2 -P "$workers" bash -c '"$b/magicq_replica_ising" "$@" > "$dest/replica-$1-$2.csv"' _
    ;;
  determinant)
    for i in $(seq 0 35); do awk -v i="$i" 'BEGIN{printf "14 %.1f 400000 %d\n",i/10,10400+i}'; done |
      xargs -n4 -P "$workers" bash -c '"$b/magicq_ising" "$@" > "$dest/determinant-$1-$2.csv"' _
    for h in .5 .8 .9 1 1.1 1.2 1.5 2; do echo "18 $h 400000 10471"; done |
      xargs -n4 -P "$workers" bash -c '"$b/magicq_ising" "$@" > "$dest/determinant-$1-$2.csv"' _
    ;;
  mixed)
    {
      for h in .1 .5 .8 1 1.2 2 4; do
        echo "80 $h 4 1e-13 80 replica"
        echo "80 $h 10 1e-13 12 dense"
      done
      for n in 20 40 120 160 192; do
        echo "$n 1 4 1e-13 $n replica"
        echo "$n 1 10 1e-13 12 dense"
      done
      echo "10 1 4 1e-13 10 replica"
      echo "10 1 10 1e-13 10 dense"
      echo "80 1 5 1e-14 80 replica"
      echo "192 1 16 1e-14 12 dense"
    } | xargs -n6 -P "$workers" bash -c '"$b/magicq_mixed_prefix" "$@" > "$dest/mixed-$1-$2-$3-$5-$6.csv"' _
    for h in .1 2 4; do
      echo "80 $h 10 1e-13 80 replica 6000000"
    done | xargs -n7 -P "$workers" bash -c '"$b/magicq_mixed_prefix" "$@" > "$dest/mixed-$1-$2-$3-$5-$6.csv"' _
    ;;
  noisy-open|noisy-ring)
    export boundary=${study#noisy-}
    for n in 2 4 6 8 10 12; do
      for seed in $(seq 14701 14710); do echo "$n $seed"; done
    done | xargs -n2 -P "$workers" bash -c '"$b/magicq_noisy_witness" "$1" 120 .002 "$2" "$boundary" > "$dest/noisy-$1-$2.csv"' _
    ;;
  critical)
    {
      for n in 10 20 40 80 120 160 192; do for cap in 6 7; do echo "$n $cap 6000000"; done; done
      for n in 80 192; do echo "$n 8 18000000"; done
    } | xargs -n3 -P "$workers" bash -c '"$b/magicq_mixed_prefix" "$1" 1 "$2" 1e-14 "$1" replica "$3" > "$dest/critical-$1-$2.csv"' _
    ;;
  mixed-fields)
    for h in .5 .8 1.2; do echo "$h"; done |
      xargs -n1 -P "$workers" bash -c '"$b/magicq_mixed_prefix" 80 "$1" 8 1e-14 80 replica 18000000 > "$dest/field-$1.csv"' _
    ;;
  mixed-sampling)
    for seed in $(seq 15931 15938); do
      for ell in 12 24 40; do echo "80 10 $ell $seed"; done
      for ell in 12 24 48 96; do echo "192 10 $ell $seed"; done
      for ell in 48 96; do echo "192 16 $ell $seed"; done
    done | xargs -n4 -P "$workers" bash -c '"$b/magicq_mixed_prefix" "$1" 1 "$2" 1e-14 "$3" sample 4096 "$4" > "$dest/draw-$1-$2-$3-$4.csv"' _
    ;;
  deep)
    for seed in $(seq 4100 4115); do
      echo "16 65535 $seed deep-open"
      echo "18 8192 $seed deep-open"
    done | xargs -n4 -P "$workers" bash -c '"$b/magicq_diffusion" "$@" > "$dest/deep-$1-$3.csv"' _
    ;;
  wide)
    for seed in $(seq 4100 4107); do echo "24 128 $seed sparse-open"; done |
      xargs -n4 -P "$workers" bash -c '"$b/magicq_diffusion" "$@" > "$dest/wide-$1-$3.csv"' _
    ;;
  *) echo "unknown series" >&2; exit 2;;
esac | {
    case "$study" in
        edge|edge-long|edge-check)
            xargs -n6 -P "$workers" bash -c '"$b/magicq_mpemba" "$@" > "$dest/edge-$1-$2-$3-$4-$5.csv"' _ ;;
        *) cat ;;
    esac
}
