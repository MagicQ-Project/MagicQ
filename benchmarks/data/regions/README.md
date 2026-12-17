# Benchmarks for subsystem measurements

Run the checks with the Python standard library from the source root.

```sh
python benchmarks/verify_regions.py > paired.csv
```

Each output row describes one task at one size. For each input we take the
median over timed calls for each implementation, then divide the reference
time by the MagicQ time. The last three ratio columns report the median
and range of these input-level ratios. They are descriptive statistics.
The range is not a confidence interval. The ratio of the two displayed
median times can differ from the median ratio.

| Question | Measurements | Reference |
|---|---|---|
| Does Hermitian pairing help when all masks are required? | [M4](apple/) and [EPYC](epyc/) dense series | Full-length Walsh rows with identical binning and postprocessing |
| How does the CPU batch scan compare with a second implementation? | [M4](apple/) Qiskit series | Qiskit tensorized Pauli decomposition and batched NumPy subset sums |
| Can we reuse an input across local noise settings? | [M4](apple/) depolarization scans | Explicit local channels and a fresh paired sweep at each setting |
| Can we compute every short block of a noisy MPO? | [EPYC](epyc/) chain series | Repeated prefix sweeps with cached exterior contractions |
| How does a batched adapter perform on short blocks? | [M4](apple/) and [Colab](l4/) | quimb with NumPy or CuPy, identical input tensors and host results |
| How does the full pure-state entropy compare? | [M4](apple/hada/) and [NVIDIA L4](l4/) | HadaMAG.jl on identical state vectors |
| Do all masks pass a check with a known answer? | [EPYC](epyc/) and [NVIDIA L4](l4/) | Products of encoded pairs, with and without terminal noise |

The first three rows isolate choices within MagicQ. HadaMAG computes
one entropy for the whole state. It does not serve as a baseline for
calculating every subsystem. The quimb timings refer to the supplied
adapter, including its choice of contractions. Some small or dense
cases favor a peer. Use results for the task, hardware and precision
you intend to run.

The [noise placement study](../../../applications/noise_placement/)
uses different inputs and does not enter these timing ratios. Its
uncertainty estimates resample circuits, not individual windows.
