# Magic spreading in random circuits

[Interactive figure](https://magicq-project.github.io/MagicQ/_static/haar.html) ·
[Run in Colab](https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb) ·
[Download the plotted values](https://raw.githubusercontent.com/MagicQ-Project/MagicQ/main/applications/haar_fig2.csv)

This example independently calculates the qubit results in Fig. 2 of X. Turkeshi, E. Tirrito and P. Sierant,
[Magic spreading in random quantum circuits](https://doi.org/10.1038/s41467-025-57704-x),
*Nature Communications* **16**, 2575 (2025). It uses MagicQ 0.7.0.
All curves come from computations. No coordinates read from the figure enter the simulations or the fit.

## First run

Open [the notebook](haar.ipynb) and run the cells in order. The first calculation
simulates 256 eight-qubit circuits on the CPU. Then the notebook plots the full
recorded data and fits the decay. To repeat this locally, keep the notebook beside
[haar_fig2.csv](haar_fig2.csv). The cells check its SHA-256 digest.

Each qubit starts in the computational zero state. At odd layers independent Haar
U(4) gates act on sites (1,2), (3,4), … . At even layers the pairs shift one site right.
There is no wraparound. Each circuit provides 20 correlated observations.

Let $P$ range over all Pauli strings without phases. The normalized fourth moment is

$$\zeta=2^{-N}\sum_P|\langle P\rangle|^4.$$

State vectors give the quenched mean $\mathbb E[-\ln\zeta]$.
The four-replica network gives the annealed entropy $-\ln\mathbb E[\zeta]$.
The averaging order matters, especially at short times. The gap is
$\Delta M_2=\ln[(2^N+3)/4]-M_2$. These are natural logarithms.
A single pair has mean moment $4/7$ after one gate. The first-layer
annealed entropy is therefore $(N/2)\ln(7/4)$ for every even size.

## Exact Pauli sums

From the repository root on macOS or Linux with C++17, build the library and
the standalone example. Use the library from the v0.7.0 tag for a versioned rerun.

~~~sh
cmake -S . -B build-haar -DCMAKE_BUILD_TYPE=Release -DMAGICQ_SHARED=ON
cmake --build build-haar --target magicq --parallel 4
cd applications
c++ -std=c++17 -O3 -pthread -I ../include haar_ed.cpp -L ../build-haar \
    -lmagicq -Wl,-rpath,"$PWD/../build-haar" -o ed
./ed --test
./ed 8 256 4 > sample.csv
python3 haar_reduce.py sample.csv > summary.csv
~~~

The driver uses a complex Gaussian QR factorization with positive real diagonal and
calls MagicQ's State::apply for each gate. The C++ fourth_moment kernel groups
amplitudes into XOR pairs and evaluates all phase patterns with a fast Walsh–Hadamard
transform. It uses $O(N4^N)$ arithmetic and $O(2^N)$ working memory per circuit.
The kernel uses a single thread. Each worker processes an independent trajectory.

The arguments are N, number of circuits, workers, first circuit ID, seed and depth.
The seed defaults to 240703929 and the depth to 20. SplitMix64 mixes the seed,
size and circuit ID before seeding MT19937-64. The following commands regenerate
[the state-vector ensemble](haar_ed.csv). Worker count can change.

~~~sh
./ed 8 65536 4 0 > n08.csv
./ed 10 8192 4 0 > n10.csv
./ed 14 64 4 1024 > n14.csv
./ed 16 8 4 1024 > n16.csv
python3 haar_reduce.py n08.csv n10.csv n14.csv n16.csv > haar_ed.csv
~~~

The last two runs are expensive. The reducer calculates the standard error of
the mean across circuits and checks Jensen's inequality. The eight N = 16
circuits form a pilot sample. There is no N = 20 state-vector curve.
For this size the only result is the tensor network.

Run **./ed --bench** to compare the fourth-moment kernel with an explicit
C++ sum over all binary parities. The two paths share the same depth-eight
states. Their execution order alternates. [Timings](haar_timing.csv) cover
three runs on an Apple M4 with five measured pairs per size after a warm-up
in each run. The medians at N = 8 were 0.110 ms and 40.53 ms respectively.
Wall times varied under system load. This is a kernel comparison with a direct
reference sum. It excludes state preparation and measures no other library.

## Four replicas

The example implements the Haar average of Eqs. (2)–(9) of the paper.
MagicQ supplies the initial state and local Pauli operators. NumPy and SciPy
perform the replica contraction in [haar_tn.py](haar_tn.py). The implementation
is specific to this ensemble and ships as example code.

For permutations of four replicas form the single-qubit Gram matrix
$G_{ab}=2^{\mathrm{cycles}(a^{-1}b)}$. The Haar projector for a two-site
gate uses the inverse of the entrywise square of G. A real orthonormal
representation reduces the 24 permutations to 14 coordinates. The two
commuting Klein four-group actions give 16 charge sectors. Their labels
combine by XOR. Splitting each sector separately reduces SVD work.

We contract from the observable toward the input. The parity of the last
layer fixes the schedule. Identical tensor pairs share one update within
each layer across all eleven finite sizes. A conserved permutation fixes
the normalization after truncation. No thermodynamic extrapolation is used.
Run the two parity schedules together as below or separately with
**--parity 0** and **--parity 1**. In the latter case combine the rows under
a single header.

~~~sh
python3 -m pip install magicq==0.7.0 numpy scipy
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 haar_tn.py --sizes 8 1024 --depth 3 --chi 300 > quick.csv
python3 haar_tn.py --chi 192 > haar_check.csv
python3 haar_tn.py --chi 300 > haar_tn.csv
python3 haar_exact.py 4 6 8 10 > exact.dat
python3 -c 'import numpy as np; np.savetxt("haar_exact.csv",np.loadtxt("exact.dat"),fmt=["%d","%d","%.17g","%.17g"],delimiter=",",header="N,t,M2,delta",comments="")'
python3 haar_fig2.py
~~~

The final command writes the joined [plot table](haar_fig2.csv) and reports the fit.
Maintainers can pass **--sync-html ../docs/_static/haar.html** to refresh the embedded
CSV. Review the numerical text and update the notebook digest after a new calculation.

## Validation

* The [untruncated permutation transfer](haar_exact.py) fixes one permutation
  by a common left action. It evaluates N = 8 and 10 without an SVD cutoff.
  These values replace the truncated estimates for **all** layers of those
  sizes in the plotted TN series. Near saturation compression can change the
  sign of a small gap. The raw columns chi192_delta and chi300_delta retain it.
* Larger sizes use nominal rank 300. The local cutoff retains near-degenerate
  groups, up to actual rank 305. Reported max_rank and max_local_loss are
  across all chains at that update. Local lost weight is not a global error bound.
  At N = 1024, t = 20, the gap at nominal rank 192 is 0.23351, compared with
  0.23344 at 300. An independent [rotated contraction](haar_rotated.csv) at 320
  gives 0.23343.
* An equal-weight fit of $\ln(\Delta M_2/N)$ against layer at N = 128, 256,
  512 and 1024, layers 8 through 18 inclusive, gives a decay rate 0.43354.
  The paper reports 0.43(3). Varying the fit window gives 0.4197 (6–16)
  and 0.4407 (10–20).
* We compared marker centers read from the [journal figure](https://www.nature.com/articles/s41467-025-57704-x/figures/2)
  on its printed linear or logarithmic axes separately. The median absolute
  difference across the 95 TN markers in (a) is 0.00064. The median absolute
  relative difference across 190 TN markers in (b) is 0.24%, with a maximum
  of 10.7% at N = 20, t = 20. At N = 1024, t = 20 the digitized value is about
  0.25195, 7.35% above our result relative to the digitized value. The origin
  of the difference remains open. At N = 64, t = 2 and 3 the two panels
  themselves imply different gaps. These comparisons rely on graphical readings of
  the journal PDF.
