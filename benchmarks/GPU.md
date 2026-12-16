# NVIDIA L4 measurements

The timing question is how long a researcher waits for a particular observable. The scalar entropy, two complete weight histograms and a stack of density matrices are different outputs. We time them separately. The [raw trials](data/l4/) are specific to one Google Colab session with one NVIDIA L4 (23,034 MiB), driver 580.82.07, CPython 3.13, NumPy 2.4.6 and CuPy 14.0.1 for CUDA 13. All quantum states use complex128. Accumulations use float64.

## Stabilizer Rényi entropy

[HadaMAG.jl](https://github.com/bsc-quantic/HadaMAG.jl/tree/68309e74b567c0ee71b80655153c09121c6dfd4e) provides an independent [CUDA implementation](https://bsc-quantic.github.io/HadaMAG.jl/dev/manual/Backends/). We used Julia 1.12.6, HadaMAG 0.1.0 and CUDA.jl 6.4.1. For each size we drew one complex Gaussian vector, normalized it and verified identical bytes for both programs by SHA-256. Both paths start with the vector in host memory and return the second stabilizer Rényi entropy in bits to the host. Timings include upload and synchronization. The Julia timer starts with a constructed StateVec. The CUDA API also returns a normalization residual which we require to be below 1e-8. MagicQ checks vector normalization. The scalar path only accumulates fourth powers. Neither path materializes the full Pauli spectrum.

We report medians of ten warm wall-clock samples through 16 qubits. A first call warms each implementation. Startup, JIT compilation and tuning are excluded. For HadaMAG we selected the fastest median of three separate tuning trials for each of four (batch, threads) choices (128,128), (128,256), (512,256), (1024,256). At 18 qubits both programs ran one warm-up and three measured calls. HadaMAG used the 16-qubit winning configuration (1024,256) without further tuning. The timing series were sequential, with some CPU compilation during large GPU runs. Cloud machine load and clock drift can affect ratios. The timings cover a single input per size.

All times below are milliseconds. The ratio divides the HadaMAG median by the MagicQ median. Across these five inputs the largest absolute entropy discrepancy was 1.78e-15 bits.

| Qubits | MagicQ | HadaMAG CUDA | Ratio | Measured calls each |
|---:|---:|---:|---:|---:|
| 10 | **0.4054** | 0.5594 | 1.38 | 10 |
| 12 | **2.3385** | 3.7814 | 1.62 | 10 |
| 14 | **37.5224** | 64.9774 | 1.73 | 10 |
| 16 | **632.6243** | 2353.9964 | 3.72 | 10 |
| 18 | **11112.8917** | 45761.7881 | 4.12 | 3 |

The [reference calls](data/l4/peer.txt) and [input hashes](data/l4/vectors.txt) accompany the measurements. The final single-tile specialization for vectors of at most 4096 entries reduced the 10-qubit median from 0.773 to 0.405 ms. With sizes measured in reverse order, the 12- and 10-qubit medians were 2.340 and 0.406 ms. Larger vectors use the unchanged two-pass implementation. The archive records the final small-vector runs in `sre7.jsonl` and `sre7_reverse.jsonl`, and the larger scalar runs in `sre6.jsonl`. The earlier implementation in `sre5.jsonl` predates the high-bit register butterflies. Each series was measured on the same L4, in separate processes.

## Weight spectra

For a Pauli string of weight w, the second and fourth powers of its expectation contribute to separate bins normalized by the state dimension. The full kernel returns both arrays along with purity, fourth moment, entropy and witness. It computes all of them even when the timer only reads the entropy. Uniform terminal depolarization at strength p multiplies these bins by powers 2w and 4w of (1-p). The same spectra can therefore serve an entire scan.

Each XOR row stores one representative of every conjugate pair. Removing a set bit shared by the two parities preserves the Pauli weight. Consecutive lanes exchange low-bit butterflies by warp shuffles. High-bit stages run on up to eight register pairs per lane. Only the intervening stages need a block barrier. Separate stripes of shared bins limit contention before a final fold. Long rows use two passes with a bounded complex workspace. Floating-point addition order can differ between GPU runs. The analytic check below tests an alternating product of T states and computational zeros through 18 qubits, including a workspace that splits the transform into uneven chunks.

| Qubits | Current full spectra (ms) | Early full spectra (ms) |
|---:|---:|---:|
| 10 | 0.879 | 0.880 |
| 12 | 2.788 | 5.590 |
| 14 | 40.990 | 77.990 |
| 16 | 697.868 | 1482.267 |
| 18 | 12030.614 | 24556.222 |

The early run in `sre3.jsonl` computes entropy through the full histogram path. It used ten trials at every size. The revised implementation in `full6.jsonl` uses ten trials except at 18 qubits, where it uses three. The 18-qubit known answer is 9 log2(4/3). The [two paths](data/l4/valid7.log) each reproduce it within 1e-14. For random vectors through 14 qubits and mixtures through nine, the maximum absolute difference from CPU moments, spectra and witnesses was 3.38e-14.

The CPU [EPYC study](epyc_accelerated/README.md) uses dense product inputs and times the C++ kernel, with state preparation and validation outside the timer. It is useful for choosing hardware, but its absolute times cannot establish a matched CPU/GPU speed ratio.

## Mixed-state fourth moments

The comparison here is with our [eager PyTorch implementation](gpu_mixed.py) of tensorized Pauli decomposition. It repeatedly resolves each 2 by 2 block into I, X, Y and Z coefficients and materializes the intermediate tensors. Both methods receive the same rank-two density matrix already on the GPU. They skip physical validity checks because the input was constructed as a normalized Gram matrix. Both return a scalar on the GPU. The timer includes Python dispatch and synchronization. Each pair alternates execution order over ten trials. At 14 qubits the input alone is 4 GiB. Supplying an untrusted density to the default public API also incurs a positivity check that can dominate the time.

| Qubits | MagicQ (ms) | PyTorch reference (ms) | Ratio of medians |
|---:|---:|---:|---:|
| 8 | **0.355** | 1.130 | 3.18 |
| 10 | **0.351** | 1.772 | 5.04 |
| 12 | **2.065** | 64.248 | 31.12 |
| 13 | **9.602** | 270.098 | 28.13 |
| 14 | **40.365** | 1137.773 | 28.19 |

The largest absolute difference across [five inputs](data/l4/mixed6.jsonl) was 8.68e-19. The 14-qubit results were 0.00010680521453420976 and 0.00010680521453420974. The near-flat time at the two smallest sizes is consistent with substantial fixed dispatch costs.

## Noisy evolution

Each layer applies H, CNOT and T followed by independent local depolarization on every site. Our [eager PyTorch baseline](torch_evolution.py) uses matrix products and partial traces. The MagicQ kernel applies the ket and bra rotations together and handles groups of up to six depolarizing channels per shared tile. The timer includes input checks, building the batch of density matrices, device execution and synchronization. The initial vector is already on the GPU. Each series uses ten alternating pairs. The intervals are percentile bootstrap intervals for the median of paired ratios, with 5,000 resamples. These two PyTorch experiments characterize the supplied implementations. They do not establish performance against an optimized external circuit simulator or compiled PyTorch.

| Qubits | Batch | Depth | MagicQ (ms) | PyTorch reference (ms) | Paired ratio, 95% interval |
|---:|---:|---:|---:|---:|---:|
| 11 | 3 | 3 | **32.70** | 711.79 | 21.70 [21.52, 21.85] |
| 12 | 2 | 4 | **118.77** | 2558.51 | 21.53 [21.41, 21.68] |

Maximum absolute entry differences were 3.05e-18 or less. The [11-qubit](data/l4/torch6.json) and [12-qubit](data/l4/torch6n12.json) trials start from random normalized vectors. In the 11-qubit case, combining channels lowered the MagicQ median from 77.84 ms (`torch2.json`) to 32.73 ms (`torch3.json`) before the final repeat. An additional [CuPy array implementation](data/l4/evo6.json) gave a ratio of medians of 21.94 on a different 11-qubit vector.

## Tensor networks

For a 128-site open Néel chain we measured four XXZ TEBD steps at dt = 0.12, anisotropy 0.7, maximum bond 64 and discarded-weight threshold 1e-12. The peak bond reached eight. A single warm GPU run took 1.56 s. Three reduced density matrices, including a noncontiguous edge pair, agreed with the CPU implementation within 3.03e-15 per entry. This low-bond experiment tests correctness. It cannot establish a speed advantage for a general MPS solver. Adaptive rank selection synchronizes small singular-value arrays with the CPU. GPU DMRG, TDVP and two-dimensional environments are outside this version.

## Framework compatibility

[PyTorch](data/l4/torch7-io.txt) 2.14.1+cu130 on a non-default stream and [JAX](data/l4/jax-io.txt) 0.11.1 in x64 mode each shared the same input pointer with CuPy. [TensorFlow](data/l4/tensorflow-io.txt) 2.21.0 used an explicit DLPack capsule through CuPy. Each 12-qubit round trip agreed with the CPU entropy within 1.78e-15. These are eager array exchanges. They do not add autograd, JIT tracing, multi-GPU execution, AMD ROCm or Apple Metal. For the subsequent CUDA 12.9 validation and the PyTorch gradient path, see [the 0.4 benchmarks](ACCELERATORS.md).

The [installed Linux wheel](data/l4/environment.txt) passed [180 Python tests](data/l4/verify7.log) with three optional TeNPy skips. All three passed on the Mac. The [Colab example](../python/examples/accelerated.ipynb) produced [these values](data/l4/notebook7.txt).

## Reproduction

Install the preview wheel with CuPy, NumPy and CUDA-enabled PyTorch. The optional interoperability checks also use JAX and TensorFlow with GPU support. Run from a directory with space for the generated vectors. Use an isolated Julia project with the indicated HadaMAG revision and CUDA.jl. Preserve the vectors between the two languages. The scripts in the checkout allow benchmarking the current Python kernels with a compatible installed C++ core.

```sh
python benchmarks/gpu_check.py torch jax
python benchmarks/gpu_frameworks.py torch
python benchmarks/gpu_frameworks.py jax
python benchmarks/gpu_frameworks.py tensorflow
python benchmarks/gpu_validation.py
python benchmarks/gpu_sre.py --sizes 10 12 14 16
python benchmarks/gpu_sre.py --sizes 18 --repeats 3
python benchmarks/gpu_sre.py --sizes 10 12 14 16 --full
python benchmarks/gpu_sre.py --sizes 18 --full --repeats 3
julia --project=. -e 'using Pkg; Pkg.add(url="https://github.com/bsc-quantic/HadaMAG.jl",rev="68309e74b567c0ee71b80655153c09121c6dfd4e"); Pkg.add(PackageSpec(name="CUDA",version="6.4.1"))'
julia --project=. benchmarks/gpu_sre.jl
julia --project=. benchmarks/gpu_sre.jl 18
python benchmarks/gpu_mixed.py
python benchmarks/gpu_evolution.py --chain 128
python benchmarks/torch_evolution.py
python benchmarks/torch_evolution.py --n 12 --batch 2 --depth 4
python benchmarks/verify_gpu.py
```

The final command verifies the archived records with the Python standard library and does not require a GPU. To check a new environment, rerun the computational scripts and compare the printed results with the archive. A first call may hit a disk cache for an already compiled shape. The recorded first-call times are therefore unsuitable for comparing cold installation costs.
