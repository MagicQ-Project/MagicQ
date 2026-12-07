# Replication Data

All commands below run from the repository root after the Release build. For a small first run, use the examples in the main README. The experiment programs write CSV to standard output and print a description of their arguments when called without arguments.

## Files and Units

| Case | Files in data/ | Definition |
| --- | --- | --- |
| Pure qubits and magic-state copies | phase.csv, copies.csv | Exact stabilizer entropy in bits, the robustness norm and its base-two logarithm. |
| Noisy qubit and noisy qutrits | robustness.csv, mana.csv | White-noise probability is the weight of the maximally mixed state. Qutrit mana uses base two. |
| Li et al., Fig. 2 | mpemba-raw.csv, mpemba-convergence.csv, mpemba-summary.csv | Open chain of 48 spins, leftmost two spins, 48 sampled pairs per layer, 21 times, three preparations and three angles. Seeds 731–780 for each interaction exponent, primary cap 48. The raw coherence is full purity minus charge-dephased purity. Take the natural logarithm of the ratio of ensemble-averaged purities. The delete-one jackknife shares geometry across the two purities. Check caps 24, 48 and 72 using seeds 731–734. |
| Liu and Clark, Fig. 5(a) | ising.csv | Even-parity ground state of the periodic 20-spin Ising ring. Twenty-seven fields, one million independent draws per field. The fourth moment is the sampled quantity. Error on its natural-log density is propagated by the delta method. |
| Xiao and Ryu, Fig. 1(e) | onset.csv | Exact spatial transfers on an infinite chain of Haar product spins at zero through three sublayers. The logarithm follows the ensemble average. |
| Finite-ring onset check | onset-finite.csv | Independent dense-circuit samples on 8 sites (200,000 circuits) and 10 sites (100,000 circuits), seed 7 with Apple libc++. Both estimators use the same circuits. The final column is the infinite-chain transfer result. |
| Xiao and Ryu, Fig. 2(a) | diffusion-raw.csv, diffusion-odd.csv, diffusion-summary.csv | 80 finite periodic chains of 16 spins, seeds 4100–4179. One period has two sublayers. Every nonzero XOR family is enumerated and the diagonal family is included exactly. The individual entropy is computed before the ensemble average. Estimate each seed's plateau by averaging its entropies at periods 32, 40 and 48. The paired ensemble standard error lies on the gap; an inverted interval is reported only for a resolved positive gap. |
| Open-boundary control | boundary-raw.csv, boundary-summary.csv | Same 80 seeds as the periodic experiment. Omit the wrap gate. Every integer sublayer from 0 to 9 is recorded, plus the per-seed plateau at 64, 80 and 96 sublayers. |
| Hydrodynamic charge | charge-kernel.csv | Independent Haar-product initial spins, exact conditional Haar mean of local charge under a brickwork twirl, 4096 sites. Its fourth moment is a transport observable. |
| Digitized comparison points | reference-li.csv, reference-liu.csv, reference-xiao.csv, reference-onset.csv, reference-*03.csv | Numerical coordinates read from the vector artists of the corresponding arXiv PDFs. No reference coordinate is an input to the numerical solver. |
| Additional v0 calculations | files ending in `03.csv` | Additional system sizes, convergence runs and sampling controls. |
| CPU measurements | cpu03-*.csv, cpu03-*.json | Raw samples, summaries and platform metadata for the CPU benchmarks. See "Timing Data" below. |

## Allocation Ledgers

Two non-overlapping ledgers record every Slurm allocation on the AMD EPYC 7H12 system, with job number, state, exit code, cores, elapsed time, limit and allocated core-hours (allocated cores times elapsed time).

| Ledger | Allocations | Allocated core-hours | Content |
| --- | --- | --- | --- |
| [runs.csv](data/runs.csv) | 9 | 31.89 | the early jobs of the experiments above and their release checks |
| [runs03.csv](data/runs03.csv) | 30 | 106.88 | later allocations used for v0, including studies, validation builds, repeated timing suites and the additional calculations of the internal review |
| both | 39 | 138.76778 | 35 completed (83.04), 3 timeouts (55.47), 1 failed environment setup (0.26) |

Timeouts and the failure are inside the totals. The failed allocation wrote valid dense and Aer timing tables before its HadaMAG phase failed; only that phase was rerun. No monetary cost is derived. The main ensembles used GCC 13.2 and libstdc++.

Seeded standard-library distributions can generate different streams across C++ libraries. Bootstrap or jackknife complete circuit seeds together across times when studying crossings. The seed/cap rows make the bond-convergence comparison possible without adding ensemble noise.

## Production Settings

The three primary ensembles and the odd-sublayer/boundary controls have Slurm examples in `hpc/`. In those scripts `paper-pilot.sbatch` builds the executables consumed by the study jobs. The partition and module names in `applications-env.sh` are site-specific. The following commands run on a workstation or inside an existing allocation, with at most four concurrent single-threaded processes:

```sh
bash applications/run_studies.sh "$PWD/build" "$PWD/results/li" 4 mpemba
bash applications/run_studies.sh "$PWD/build" "$PWD/results/liu" 4 ising
bash applications/run_studies.sh "$PWD/build" "$PWD/results/xiao" 4 diffusion
bash applications/run_studies.sh "$PWD/build" "$PWD/results/odd" 4 odd
bash applications/run_studies.sh "$PWD/build" "$PWD/results/open" 4 open
python3 applications/plots/aggregate.py --collect results/li results/liu results/xiao results/odd --open results/open
python3 applications/plots/compare.py
```

For the odd clock control, run `magicq_diffusion 16 65535 SEED odd-sublayers` for the same 80 seeds. The open-chain control uses `open-sublayers` and consumes the wraparound gate from the random stream without applying it. The distributed CSVs can be plotted without a cluster. The four-replica onset and analytic charge kernel use `magicq_onset` and `magicq_charge_mode`. The additional executable `magicq_onset_check` samples finite rings as an independent comparison with the four-replica onset. For the crossing check, run `python3 applications/plots/crossings.py` from the repository root.

## Figure Digitization

The [source-file manifest](data/reference-files.csv) records the arXiv versions, figure numbers, download links and SHA-256 digests used for digitization. Save the public PDFs as `2512.06775.pdf`, `2405.19577.pdf` and `2606.13606.pdf` in a common directory and pass that directory to `python3 applications/plots/read_reference.py`. The parser checks the expected geometry of the published version. The additional digitizers `read_reference_haug.py`, `read_reference_lami.py`, `read_reference_mixed.py` and `read_reference_noisy.py` do the same for the later sources and need PyMuPDF.

## Numerical Checks

Run `python3 applications/plots/compare03.py` to recompute the comparisons from the archived CSV files. The script requires NumPy and pandas.

| Question | Files | Command |
| --- | --- | --- |
| Haug–Tarabunga Fig. 4(a) at h = 1 with the source's bond dimension 10, N = 80 | referee-critical03.csv, referee-critical-summary03.csv, referee-critical-cost03.csv | `python3 applications/plots/summarize_referee.py critical` (Slurm example `hpc/referee-critical.sbatch`) |
| Sixteen circuit layouts for Haug–Tarabunga Fig. 2(a) | referee-layouts03.csv, referee-noisy-summary03.csv | `python3 applications/plots/referee_controls.py build results/controls`, then `summarize_referee.py noisy` |
| Depth-N brickwork Clifford dressing of the phase states | referee-brickwork03.csv, referee-brickwork-summary03.csv | `summarize_referee.py brickwork` |
| Finite-cap truncation against the exact state and a literal cap-64 replay | referee-truncation-m4-03.csv, referee-truncation-amd-03.csv | `python3 benchmarks/check_truncation.py --help` |
| Three timing sweeps and their ratio ranges | referee-timing/, cpu03-referee-ranges.csv, cpu03-referee-internal-ranges.csv | `python3 benchmarks/summarize_referee.py`, `python3 benchmarks/summarize_internal.py` |
| Sampling and replica cost against bond dimension | referee-network-m4-03.csv, referee-network-amd-03.csv, cpu03-referee-bond-cost.csv | `python3 benchmarks/referee_networks.py build results/bond --machine NAME` |

The cap-10 result agrees with the digitized published curve at graph precision (RMS 4.2e-5 nats over 80 blocks, against 2.6e-3 nats at cap 8); this is agreement with a figure, not a converged exact result. None of the sixteen layouts reproduces the published rise of Fig. 2(a). In the brickwork test the analytic M2 lies inside every reported Hoeffding interval; the test does not replicate the source's individual circuits.

## Timing Data

`cpu03-MACHINE-SUITE.csv` hold every timed sample of the first sweep and `cpu03-*.json` the platform metadata; `cpu03-summary.csv`, `cpu03-hadamag-summary.csv`, `cpu03-mps-summary.csv` and `cpu03-prefix-summary.csv` are the summaries. The second and third sweeps are under `referee-timing/`. A ratio range is the minimum and maximum over the three separately started sweeps of the ratio of medians; it is an empirical range, not a confidence bound. The benchmark scripts in [benchmarks](../benchmarks/) specify the inputs, worker counts and timed regions.
