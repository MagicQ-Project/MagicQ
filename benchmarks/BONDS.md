# Large-bond tensor networks

The 0.6.0 preview separates three practical questions. Can a ground-state calculation reach the requested rank? How much workspace does its local Hamiltonian action need? How much time and memory does it take to differentiate a local magic witness through the entire MPS?

All GPU measurements below used a single Google Colab NVIDIA L4, CUDA 13, CuPy 14.0.1 and PyTorch 2.14.1. Both quimb comparisons use version 1.16.0. The [L4 records](data/l4_06/) and [M4 records](data/m4_06/) include the raw trials. A time is a synchronized median after one warmup. Allocation peaks refer to one library's live tensors or arrays. They exclude the CUDA context and memory allocated directly by external libraries.

## Full two-site sweeps

A 20-site chain has ten nested pairs. The seed has nine entangled pairs across the central cut and a product pair in the middle. Its central rank is 512. Each full sweep makes 38 two-site splits. An independent dense checker applies the Hamiltonian by bit operations and compares the result with the exact ground state. The distance to that state bounds the smallest Schmidt coefficient from below. All timed solves passed the [rank and accuracy checks](../docs/BOND_DMRG.md).

| Solver and input | Rank | Time (s) | Peak (MiB) | Worst residual | Schmidt lower bound¹ |
|---|---:|---:|---:|---:|---:|
| 0.5, real seed, complex arithmetic | 512 | 7.044 | 988.0 | 1.31e-13 | 0.0441942 |
| 0.6, real seed, complex arithmetic | 512 | 2.771 | 732.0 | 3.35e-12 | 0.0441942 |
| 0.6, real seed, real arithmetic | 512 | 0.931 | 495.3 | 2.12e-12 | 0.0441942 |
| 0.6, real seed, real arithmetic | 1024 | 5.767 | 1,635.1 | 2.43e-11 | 0.0312500 |
| 0.6, complex seed, complex arithmetic | 1024 | 20.342 | 3,243.6 | 5.66e-11 | 0.0312500 |

Timings include environment construction, Krylov iterations, SVDs and the final energy. They exclude creation of the input and independent validation. A separate instrumented solve measured peak live CuPy allocations including the resident seed. The real and complex seeds are different physical states. The two rows with the same real seed at rank 512 isolate arithmetic dispatch. The previous implementation used complex arithmetic for that seed. CPU validation also certified [rank 1024 on an Apple M4](data/m4_06/real1024.jsonl).

¹ The last column is rounded for display. Every 1024-rank certificate exceeds 0.03124999. In the real rank-1024 instrumented run, 211 local actions occupied 3.250 s of stream time and 38 SVDs took 0.900 s. These are separate event measurements. They do not include every stage of the solver.

These chains have a known ground state, an entangled start and a single largest bond. A generic frustrated system may require many sweeps. Long chains with a plateau of large bonds put different demands on the environment cache.

## Open XX chain

To test conventional convergence, we started each solver at the same Néel product state on 128 sites. The two CPU solvers use a bond cap of 64, six complete sweeps, cutoff $10^{-12}$, local tolerance $10^{-10}$ and a Krylov space of 32. The [accuracy protocol](../docs/ACCURACY_CHAIN.md) verifies energy per site to $10^{-7}$ and every nearest-neighbor density to trace distance $10^{-4}$ against the free-fermion solution. The tests set two-thread limits. Each pair in the table uses the same arithmetic precision. The native C++ solver is outside this comparison.

| Solver | Type | Run | Median (s) | Worst energy error per site | Worst trace distance |
|---|---:|---:|---:|---:|---:|
| quimb DMRG2 | float64 | 1 | 27.04 | 1.363e-08 | 2.015e-06 |
| MagicQ NumPy | float64 | 1 | 15.41 | 1.363e-08 | 2.019e-06 |
| quimb DMRG2 | float64 | 2 | 19.24 | 1.363e-08 | 2.015e-06 |
| MagicQ NumPy | float64 | 2 | 15.36 | 1.363e-08 | 2.019e-06 |
| quimb DMRG2 | complex128 | 1 | 54.47 | 1.363e-08 | 2.018e-06 |
| MagicQ NumPy | complex128 | 1 | 38.94 | 1.363e-08 | 2.019e-06 |
| quimb DMRG2 | complex128 | 2 | 71.79 | 1.363e-08 | 2.018e-06 |
| MagicQ NumPy | complex128 | 2 | 54.79 | 1.363e-08 | 2.019e-06 |

These runs use a shared desktop. Both methods run first in alternating trials. The second run repeated the comparison after the other local kernel benchmarks finished. Absolute timings varied with machine load. No comparison between the M4 and L4 is implied.

## Local contraction

For each two-site center, contract five channels as $\sum_g L_g X R_g^T$. Both sides have dimension $2\chi$. Each implementation receives the same device arrays. The quimb baseline uses `array_contract` with a fixed two-product path on CuPy. This compares one action, independent of the eigensolver. The previous expression materializes a batch of channel products. The CUDA streaming path accumulates into the output through cuBLAS and reuses one temporary. Each trial includes construction of the operator and three applications. The table reports per-action milliseconds over five trials, with times and incremental peaks in the same column order.

| Bond | Type | Path | MagicQ | Previous | quimb | Peaks (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 64 | float64 | packed | 0.3021 | 0.2959 | 0.3284 | 2 / 1.875 / 2 |
| 64 | complex128 | packed | 0.6071 | 0.6654 | 0.6465 | 4 / 3.75 / 4 |
| 128 | float64 | batched | 0.9741 | 0.9766 | 1.08 | 7.5 / 7.5 / 8 |
| 128 | complex128 | batched | 3.65 | 3.657 | 4.803 | 15 / 15 / 16 |
| 256 | float64 | batched | 7.246 | 7.241 | 7.961 | 30 / 30 / 32 |
| 256 | complex128 | batched | 27.43 | 27.43 | 31.52 | 60 / 60 / 64 |
| 512 | float64 | batched | 53.52 | 53.52 | 53.68 | 120 / 120 / 128 |
| 512 | complex128 | streamed | 211.8 | 210.4 | 211.9 | 32 / 240 / 256 |
| 1024 | float64 | streamed | 422.7 | 418.2 | 423.9 | 64 / 480 / 512 |
| 1024 | complex128 | streamed | 1668 | 1667 | 1672 | 128 / 960 / 1024 |

The peaks include temporary arrays and the output. The input tensors, Krylov basis and the rest of the chain are excluded. Large double-precision products took similar times. The main gain there is the smaller working set. On the L4, packing at bond 128 (projected dimension 256) slowed complex contractions. The final GPU cutoff is projected dimension 128, equivalent to bond 64 for this square center. [Packed trial](data/l4_06/packed_kernel128.jsonl) and [retuned trial](data/l4_06/kernel128.jsonl) use the same inputs. Other GPUs can have different crossover points.

For a [single real action at bond 2048](data/l4_06/workspace2048.jsonl), the incremental allocator limit was 384 MiB. The previous expression exceeded this budget. The streamed action peaked at 256 MiB and took 3.33 s. The 11 resident input matrices alone used 1,408 MiB. The relative Frobenius error for 256 independently contracted bilinear projections was $3.76\times 10^{-15}$. A full DMRG sweep at bond 2048 remains untested.

## Differentiable magic

The MPS ramps double the virtual dimension until they reach $\chi$. On the plateau the two Kraus matrices are proportional to unitaries with squared weights 0.8 and 0.2. Their relative unitary is traceless. The transfer preserves a flat virtual spectrum, so the central spin has density $\mathrm{diag}(0.8,0.2)$ before a rotation by $\theta=0.37$ about $y$. At 48 sites and bond 1024 the plateau contains 28 sites. For $x=0.6\sin\theta$ and $z=0.6\cos\theta$ the exact witness is

$$
W_2 = 3\log_2(0.68)-\log_2[(1+x^4+z^4)/2].
$$

The test differentiates through the rotation and **all** complex128 site tensors. quimb uses `partial_trace_exact` with a prescribed inward path on PyTorch. All implementations use the same final witness and PyTorch autograd. The check compares the value to the formula, the angular gradient to a centered difference with step $10^{-5}$, and every site gradient to the default contraction. Tolerances are $10^{-10}$, $10^{-8}$ and $10^{-9}$, respectively.

| Sites | Bond | MagicQ (s) | Replay (s) | quimb (s) | Peaks in order (MiB) | Max gradient difference |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 0.1126 | 0.1741 | 0.1211 | 164.8 / 135.7 / 222.2 | 2.17e-16 |
| 96 | 256 | 0.4331 | 0.6114 | 0.4974 | 438.0 / 356.3 / 601.9 | 6.16e-16 |
| 64 | 512 | 1.1946 | 1.6574 | 1.4125 | 1,021.0 / 833.3 / 1,406.9 | 4.68e-16 |
| 48 | 1024 | 6.2520 | 8.6417 | 7.5475 | 2,593.0 / 2,116.3 / 3,562.9 | 5.33e-15 |

Peaks include the inputs and all returned gradients, measured by `torch.cuda.max_memory_allocated`. Input generation, reference checks and host copies of gradients are outside the timer. Each method was warmed separately, in fixed order. Three repetitions were measured at bonds 512 and 1024, five at 128 and 256. The default optimizes speed. Select `checkpoint=True` to reduce activation memory and accept additional contraction work. At small sizes the launch and bookkeeping cost of this option can dominate.

At bond 1024 the [first pass](data/l4_06/initial_grad1024.jsonl) needed 7.453 s. Reusing a product in the closed-environment adjoint brought this to 6.252 s in the [second pass](data/l4_06/candidate_grad1024.jsonl) and 6.252 s in the [final wheel](data/l4_06/grad1024.jsonl). The 256 and 512 gradient rows use the second pass, before an additional cache fix for nested `torch.func` calls. These runs use ordinary autograd. The 128 and 1024 rows use the final wheel. The local kernel measurements at all sizes except 128 precede the adjustment to the dispatch boundary. Their selected paths are unchanged. All 0.6 full-sweep rows above use the final wheel.

## Reproduction

Install the checkout and a compatible GPU build of PyTorch. Use one CuPy build, quimb 1.16.0, autoray 0.11.0 and cotengra 0.8.4. Run these commands from the checkout root.

```bash
python benchmarks/bond_dmrg.py --backend cuda --pairs 10 --real --repeat 4 --profile
python benchmarks/bond_dmrg.py --backend cuda --pairs 10 --repeat 4 --profile
python benchmarks/bond_dmrg.py --backend cuda --pairs 9 --real --force-complex --repeat 4 --profile
python benchmarks/accuracy_chain.py --task dmrg --sites 128 --dmrg 64:6,80:7 --dmrg-dtype float64
python benchmarks/accuracy_chain.py --task dmrg --sites 128 --dmrg 64:6,80:7 --dmrg-dtype complex128
python benchmarks/dmrg_kernel.py --backend cuda --bond 1024 --channels 5 --quimb
python benchmarks/bond_workspace.py --bond 2048 --mib 384
python benchmarks/bond_grad.py --device cuda --sites 48 --bond 1024
```

For historical comparisons, pass `--old` with the corresponding `gpu_sweeps.py` or `torch_mps.py` from local revision `2abe9ee`. The isolated kernel benchmark includes its previous expression directly. The [verification script](bond_report.py) checks the stored GPU records without starting a GPU.

```bash
python benchmarks/bond_report.py benchmarks/data/l4_06/*.jsonl
python benchmarks/accuracy_chain_report.py benchmarks/data/m4_06/xx*.jsonl
```
