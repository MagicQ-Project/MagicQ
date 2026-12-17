# Noise placement in a spin chain

This example compares local noise after every circuit layer with one noise
channel at the end. For short chains it evolves the density matrix directly.
For longer chains it contracts matrix-product operators (MPOs) in the
backward light cone of each group of intervals. Use a CPU with MagicQ
0.8.0 and NumPy. The independent check also uses SciPy.

## First comparison

Start from T|+⟩ ⊗ |0⟩. Apply identical local depolarization before and
after the CNOT. Compare with depolarization only after the CNOT.

```python
import magicq as mq


def pair(before, after):
    rho = mq.Density.pure(mq.State.zero(2))
    mq.Circuit(2).h(0).t(0).apply(rho)
    for site in (0, 1):
        rho.depolarize(site, 1 - before)
    mq.Circuit(2).cnot(0, 1).apply(rho)
    for site in (0, 1):
        rho.depolarize(site, 1 - after)
    return rho


a = 0.84
c = (a**6 * (2 + a * a) / 3) ** 0.25
for rho in (pair(a, a), pair(1, c)):
    print(rho.purity(), mq.robustness(rho))
```

Each output has purity 0.487618 to six decimal places. The first has
robustness 1, the second approximately 1.014584. Both single-site
reductions are maximally mixed. The two-site order-two witness is
negative in both cases. Run `python two_qubits.py` to check the
parity-sector formulas across 1,001 values of a.

## Reproduce the calculation

Run from this directory. Each run writes its own output directory.

```sh
python simulate.py pilot --workers 3
python summarize.py pilot
python simulate.py full --split test --workers 3
python summarize.py full
python coverage.py full
python independent_check.py full
python follow_up.py ten --workers 3
python coverage.py ten
python independent_check.py ten
python local_match.py ten
python long_chain.py long --workers 3
```

Choose fewer workers on a small laptop. The pilot has eight circuits.
Only the full run contributes to the eight-site estimates. The ten-site
follow-up is a separate experiment. To regenerate just its summary, run
`python follow_up.py ten --summary-only`.

## Circuit ensemble

Start in the product state |+⟩ on eight sites. At every site of every
layer, draw an independent sign for an Rz rotation of magnitude π/4 and
apply H with probability 1/2 after that rotation. Apply CNOTs with
independent random directions on alternating sets of adjacent bonds.
The first layer starts with bond (0, 1), the second with bond (1, 2).
Use open boundaries. Sample the state after layers 2, 4 and 6. A given
seed supplies the same gates to all noise paths, rates and channels.

- **Interleaved** applies independent noise to every site after every layer.
- **Cumulative** applies noise once, after layer t, with attenuation (1 − p)^t.
- **Calibrated** applies noise once, with its strength chosen on separate
  circuits as described below.

The two channel families are local depolarization and Z dephasing. The
per-layer probabilities are 0.04 and 0.09. Depolarization multiplies the
three Bloch components by 1 − p. Dephasing multiplies X and Y by 1 − p
and leaves Z unchanged. In Pauli-error notation its phase-flip probability
is p/2.

For every family, rate and depth, fit one terminal probability across all
seven adjacent pairs of all 16 training circuits. The target is the mean
interleaved two-site purity. The terminal purity is a quadratic polynomial
in squared attenuation. Its coefficients are sums of squared Pauli
expectations divided by four, grouped by the number of affected sites.
The code checks this formula against direct channel application and uses
bisection. Every training residual is recorded. This calibration constrains
one average. Individual test states need not have matching purities.

PCG64 seeds 54000–54015 train the model, 55000–55007 form the pilot and
56000–56063 form the test set. Controls use seeds 57000 and 57001. They
cover the noiseless limit, commuting local rotations without CNOTs or H,
and a stabilizer-only circuit with angles ±π/2. For the last control we
check that neither path yields a positive witness or robustness above one
within the stated numerical precision. Clifford circuits can still give
different output states under the two noise schedules.

## Observables

Each eight-site state has 36 nonempty contiguous intervals. MagicQ computes
second and fourth Pauli moments with the support table. Both terminal
depolarization paths reuse the noiseless table. Dephasing and interleaving
are evaluated directly. Every interval is also checked by tracing down to
that interval and recomputing its moments at tolerance 1e-10.

For lengths one to three the [robustness of magic](https://doi.org/10.1103/PhysRevLett.118.090501)
decides membership up to numerical tolerance. The single-qubit calculation
uses the stabilizer octahedron. The other two sizes use linear programs.
Robustness up to 1 + 1e-10 is consistent with a stabilizer mixture. Values
above 1 + 1e-6 indicate magic. Intermediate cases are counted separately
and remain in the denominator. `independent_check.py` recomputes the first
test seed with NumPy, generates stabilizer projectors by Clifford closure,
and solves a separate linear program using SciPy HiGHS.

The ordinary and filtered [order-two magic witnesses](https://doi.org/10.1038/s41534-026-01189-z)
are in bits. A filtered value is omitted if the dimension times purity is
within 1e-12 of one. The third test projects onto the all-zero and all-one
strings, then applies the single-qubit octahedron test to the decoded
block. For diagonal entries u, v and off-diagonal element z, the success
probability is u + v. The unnormalized margin is
2 (|Re z| + |Im z| − min(u, v)). This uses the structure of
[X states](https://arxiv.org/abs/2609.38319),
[syndrome conditioning](https://arxiv.org/abs/2610.38554) and
[parity decoding](https://arxiv.org/abs/2605.22603).
A witness or margin above 1e-8 certifies magic. A failed test leaves the
status open. A positive test on a long interval can come from a shorter
one already known to carry magic. The coverage table also counts gains
after checking all contained contiguous intervals.

## Statistics and files

Each terminal model is compared with the interleaved state on the same
21 intervals of lengths one to three. The pooled denominator is
64 circuits × 12 channel, rate and depth settings × 21 intervals.
The two directions of disagreement are tabulated separately. Summaries
average over overlapping intervals within circuits before drawing 5,000
paired circuit bootstrap samples (PCG64 seed 58113). The bounds are
pointwise 95% percentile intervals conditional on the training fit.
They describe circuit variation. They are not simultaneous significance
tests across settings.

The ten-site follow-up uses the largest observed eight-site calibrated
disagreement among the 12 settings, dephasing at p = 0.09 and depth 4.
That choice was exploratory. The ten-site calculation uses fresh training
seeds 64000–64015 and test seeds 66000–66031, fits a new probability and
has 27 short intervals per circuit. Keep its estimates separate.

| Output | Contents |
|---|---|
| `environment.json` | Versions, seeds and SHA-256 of the uncompressed interval CSV |
| `training.csv` and `calibration.csv` | Pair polynomials, fitted probabilities and residuals |
| `controls.csv` | Maximum absolute matrix-entry differences and Clifford control bounds |
| `intervals.csv.gz` | All windows, including weights, margins and missing-value flags |
| `per_circuit.csv` | Paired statistics for each test circuit and model |
| `summary.csv` | Estimates and bootstrap limits by channel, rate, depth and interval length |
| `coverage.csv` | Interleaved detections by length and overlap with shorter evidence |

## Matching each interval separately

The ten-site sensitivity check solves for one terminal dephasing strength
per interval, using the interleaved purity of that interval. This fit uses
test outcomes directly. It answers a different question from the
held-out comparison. Could a discrepancy survive even at exactly the
same local purity? Of 864 intervals, 693 admit a physical solution.
On those, 46 robustness labels differ. The largest absolute purity
residual is below 4 × 10⁻¹⁵. The other 171 targets lie outside the
attainable range. Their rows have empty terminal columns in
`local_match.csv`. Because overlapping intervals use different strengths,
the fitted marginals need not come from a single physical chain.

## Local observables on longer chains

`long_chain.py` fixes depth four and dephasing strength 0.09. It generates
one connected open chain per seed, including gates across the boundaries
of adjacent computational regions. A disjoint layer of nearest-neighbour
gates increases the support of an observable by at most one site at
each end. Each group of 128 consecutive left endpoints therefore needs
five extra sites on the right to include the longest interval, plus
four sites on each side for the evolution. Clip at the physical boundaries.
Restrict all four layers to that region in their original order. The
initial state is a product, and all noise operations act on individual
sites. Local reductions are thus exact up to roundoff. The calculation
gives local information through length six and makes no estimate of
global magic or late-time behaviour.

The MPO for a CNOT adds a four-valued bond carrying the control's ket
and bra bits. The target flips its two bits by XOR with this label.
Every bond occurs twice at depth four, so the bond dimension is at
most 16. This construction requires no factorization or truncation.
Local gates act by unitary conjugation. Dephasing attenuates the two
off-diagonal physical components. These operations preserve positivity
and trace, which justifies importing the tensors with
`MPO.from_verified_tensors`. MagicQ contracts all intervals, applies the
terminal channels and solves the local robustness problems.

For each size, fit a new terminal probability using all adjacent pairs
from 16 training circuits. On each of 32 independent test circuits
compute moments and projection tests for all 6N − 15 intervals of lengths
one through six. Sample 16 starts without replacement at each of lengths
one, two and three for robustness, with identical endpoints for all three
noise paths. Each size gives 1,536 paired robustness comparisons per
terminal model. PCG64 sampling uses the circuit seed plus 1,000,000.
Resample whole circuits together with their sampled intervals, conditional
on the calibration, as in the short-chain calculation.

| Sites | Training seeds | Test seeds |
|---|---|---|
| 128 | 70000–70015 | 70100–70131 |
| 256 | 71000–71015 | 71100–71131 |
| 1,024 | 72000–72015 | 72100–72131 |

The script checks every interval up to length six against dense evolution
on eight and ten sites at seeds 78000 and 78001, grouping three left
endpoints at a time. The third path in this check uses a fixed terminal
dephasing strength of 0.38. It also recomputes all three paths with
61 endpoints per group for the first test circuit at each size. Each
sampled block is independently reduced from the MPO and checked against
the sweep. The absolute tolerance for these comparisons is 10⁻⁹.

In `long/summary.csv`, `purity_difference` is the signed mean adjacent-pair
purity of the terminal model minus the interleaved value on test circuits.
`witness_mae_4_6` is the mean absolute difference in the order-two witness
on intervals of lengths four through six. `projection_positive_4_6` counts
the fraction of such intervals with positive interleaved margin above
10⁻⁸. Robustness values for every sampled interval are in
`robustness_N.csv`. Only the first test seed has a `slab_drift` value in
`per_circuit_N.csv`.

The reference run yielded these held-out results with calibrated terminal
noise. The last column is a percentage of the 1,536 paired short intervals.

| Sites | Terminal probability | Mean pair purity difference | Interleaved only | Terminal only | Disagreement (95% interval) |
|---|---|---|---|---|---|
| 128 | 0.39600 | −0.001035 | 75 | 42 | 7.62% (6.45–8.98%) |
| 256 | 0.39378 | −0.000064 | 76 | 40 | 7.55% (5.99–9.24%) |
| 1,024 | 0.39422 | +0.000211 | 68 | 46 | 7.42% (6.05–8.85%) |

At 1,024 sites, the 114 disagreements split into zero on one site, 26
on pairs and 88 on triples, each out of 512 comparisons. The cumulative
model gave 119 disagreements, 24 interleaved only and 95 terminal only.
Close average purities can mask discrepancies in either direction.

## Independent size check

Use a single CPU worker to repeat the depth-four dephasing study on
8,192 sites with fresh circuits. The fit uses all adjacent pairs of
eight training seeds 73000–73007. For each of 16 test seeds 73100–73115,
the script selects 64 starts per length for robustness. The denominator
is 3,072 intervals per terminal model. The larger sample per circuit
and smaller number of seeds distinguish this check from the series above.
The same bootstrap procedure resamples 16 complete circuits.

```sh
python large_chain.py large
python cone_check.py large
```

The independent check uses NumPy and SciPy. For each sampled block
of the first test seed, it follows the exact CNOT bonds backwards to
identify which input sites can affect the block. It computes the first
layer as a product of disjoint pairs with open ends, then evolves dense
matrices. After each layer it traces out sites that cannot affect the
desired block. It solves each of the resulting 576 robustness problems
with HiGHS and an independently constructed stabilizer dictionary.

The fitted terminal probability is 0.394375. The mean held-out pair
purity differs from the interleaved value by −0.000156. Nevertheless
the two schedules yield different robustness labels on 222 of 3,072
sampled blocks (7.23%, pointwise 95% interval 6.28–8.20%). Of these,
152 show magic only with interleaved noise and 70 only with terminal
noise. The disagreements occur on 2 single sites, 53 pairs and 167
triples among 1,024 blocks of each length. The cumulative model gives
243 disagreements (49 interleaved only, 194 terminal only). These
numbers describe local intervals at the selected depth and noise rate.

## Streaming the local observables

The 65,536-site variant generates the same gate ensemble as the small
density-matrix calculation. It retains the random choices for the entire
chain and constructs one group of 128 starts at a time. Each MPO
therefore covers at most 141 sites.
The cost at fixed depth and maximum interval length grows linearly with
the number of sites. Deeper circuits enlarge the light cone and increase
the MPO bond dimensions.

```sh
python streaming_chain.py stream --workers 3
python stream_check.py stream --all --workers 2
python stream_check.py large --all --workers 2
```

Omit `--all` to check only the first test seed. For a run with multiple
workers, set the BLAS thread limit to one per worker. The `large` directory
in the last command comes from the 8,192-site calculation above.

For 65,536 sites, PCG64 seeds 74000–74015 supply all 1,048,560 adjacent
pairs used to fit the terminal probability. The test seeds are 74100–74131.
Each circuit supplies 64 uniformly chosen starts per length for robustness
at lengths one through three. For each of lengths four through six, five
additional starts are sampled without replacement with seed equal to the
circuit seed plus 2,000,000. Every selection is shared by all schedules.
The main run compares the sweep with direct measurements of the sampled
blocks. It also checks the first test circuit using a second partition
with 61 starts per group. The output keeps only the 6,144 short blocks,
the 1,440 longer probe rows (three paths per block), the training data
and summary statistics.

The independent check regenerates the gates one random choice at a time.
It uses dense matrices on the exact causal support of each sampled
interval. For the longer intervals, it applies the second layer of CNOTs
as an index permutation and traces out exterior bits before materializing
the density matrix. A direct change of basis gives all Pauli coefficients
of the retained block. The check compares purity, fourth moment, witness,
projection probability and projection margin at tolerance 10⁻⁹. On short
blocks it solves the robustness problem with HiGHS at primal and dual
feasibility tolerances of 10⁻¹⁰, comparing both numerical thresholds as
well as the objective values.

The streaming run covered 12,582,432 intervals per schedule. Fitting a
terminal dephasing probability of 0.393271 gave a mean held-out pair
purity difference of −0.0000204. Each test circuit still had between
6 and 22 classification changes among its 192 sampled short blocks.
The 452 changes amount to 7.36% (pointwise 95% interval 6.74–7.98%).
The cumulative model gave 517 changes (8.41%). Counts compare the same
positions under each schedule.

| Block length | Paired blocks | Interleaved only after calibration | Terminal only after calibration |
|---|---|---|---|
| 1 | 2,048 | 1 | 1 |
| 2 | 2,048 | 44 | 47 |
| 3 | 2,048 | 213 | 146 |

The terminal channel matches one average on the training set. Individual
circuits and intervals generally have different purities. The two-qubit
calculation and the interval-by-interval fit above address the separate
question of equal local purity.
