# MagicQ article: technical notes

These notes accompany the article *MagicQ: a high-performance library for studying quantum magic in pure and mixed many-body states* ([arXiv:2612.20433v2](https://arxiv.org/abs/2612.20433)). The appendices of the article give the core algorithms and estimators (Appendix A) and the numerical validation and benchmark settings needed to reproduce its figures (Appendix B). The material that the article refers to but no longer reproduces is collected here:

- the derivation of the transform and the implementation, interface and threading details;
- the conditions under which positivity is checked;
- the seeds, per-point statistics and platform conventions of the validation studies, with further runs;
- the archived benchmarks of release v0 and the earlier run of the timing comparison, including every cell in which another program was faster or more accurate.

## Versions

The article describes release 0.1.1 of MagicQ. The timings of Fig. 8 and Table 2 of the article were measured with commit [`577a770`](https://github.com/MagicQ-Project/MagicQ/commit/577a770b39f9cd2845a39f413581572159d43464), whose library sources are those of release 0.1.1 apart from the version number. Compared with release v0, this commit changes `fourth_moment` (§3.5). The archived benchmarks of §3.5 and §3.6 were made with release v0, except the earlier run of the timing comparison, whose build predates commit `577a770`, so their timings need not hold for release 0.1.1.

## How to read these notes

Sections 1–3 reproduce, in full and without omissions, the previous three-part appendices of the article, converted from LaTeX to Markdown. In them, "this appendix" means the corresponding section of these notes, and "this article" means the MagicQ article. Their LaTeX source is kept verbatim in [`archived-appendices.tex`](archived-appendices.tex). Section 4 gives one derivation that the current appendices state only in short form.

Numbering follows two conventions:

- Section, figure, table, algorithm and equation numbers without a § sign refer to the current version of the article.
- § numbers and the equation tags (T1)–(T6) refer to these notes.

Reference numbers refer to the list at the end of these notes, not to the bibliography of the article.

## Where the article points to these notes

| Place in the article | Topic | Here |
|---|---|---|
| Sections 4.3, 4.4 and 7.1 | merged radix-4 and radix-8 stages, fourth powers accumulated in the last stage, real transforms; threading rules | §1.3 |
| Appendix A | derivation of the Walsh–Hadamard transform; interface fields | §1.1, §2.2 |
| Section 5.1 | how gates act on an MPS and how bonds are truncated | §2.1 |
| Section 5.4 | DMRG sweeps, operator MPOs and diagnostics | §2.1 |
| Section 5.3 and Section 8 | when positivity is checked (dense check up to eight sites) | §2.3 |
| Appendix A.2 | second-order bias of the sampled $`M_2`$ | §4 |
| Section 6 | seeds, per-point statistics and platform conventions | §3.1–§3.4 |
| Section 6.1 | rings of 28 and 32 sites; number of draws needed | §3.2 |
| Section 6.3 and Appendix B.3 | other preparations of the source; offset of Fig. 7(a), including the one-layer shift; further checks of Fig. 7(b) | §3.4 |
| Appendix B.4 | earlier run of the timing comparison; `git checkout` of the timed commit | §3.5 |
| Section 7.1, Section 8 and Appendix B.4 | archived benchmarks on an Apple M4 and with four workers; comparison with Qiskit Aer; cells in which another program was faster or more accurate | §3.5, §3.6 |

## 1. Dense algorithms

This appendix derives the transform of Section 4 and the sign rules behind Algorithm 1. For a pure state Eq. (10) is Eq. (3) of Ref. [1].

### 1.1 Pauli convention and the XOR transform

Label the qubits $`j=0,\dots,n-1`$ and a basis state by the integer $`b=\sum_jb_j2^{j}`$, so that qubit 0 is the least significant bit. Two $`n`$-bit masks $`x`$ and $`z`$ define the Pauli string [2]

```math
P(x,z)=\mathrm i^{|x\wedge z|}X^{x}Z^{z},
```

(T1)

where $`X^{x}=\prod_jX_j^{x_j}`$, $`Z^{z}=\prod_jZ_j^{z_j}`$, $`\wedge`$ is the bitwise AND and $`|\cdot|`$ counts set bits. Since $`\mathrm i^{|x\wedge z|}=\prod_j\mathrm i^{x_jz_j}`$, qubit $`j`$ carries $`I`$, $`X`$, $`Z`$ or $`\mathrm iXZ=Y`$ for $`(x_j,z_j)=(0,0)`$, $`(1,0)`$, $`(0,1)`$ or $`(1,1)`$. Every string is therefore Hermitian, $`P(0,0)`$ is the identity, and the weight of $`P(x,z)`$, the number of qubits on which it acts, is $`|x\vee z|`$. With $`Z^{z}|b\rangle=(-1)^{b\cdot z}|b\rangle`$, where $`b\cdot z=|b\wedge z|`$ modulo 2, and $`X^{x}|b\rangle=|b\oplus x\rangle`$, the expectation value of a string in a state $`\rho`$ is

```math
\begin{aligned}
r_{x,z}=\mathrm{Tr}[\rho\,P(x,z)]&=\mathrm i^{|x\wedge z|}\sum_b(-1)^{b\cdot z}\langle b|\rho|b\oplus x\rangle \\
&=\mathrm i^{|x\wedge z|}\,\widehat D_x(z),\qquad \widehat D_x(z)=\sum_b(-1)^{b\cdot z}D_x(b),
\end{aligned}
```

which is Eq. (10) with $`D_x`$ of Eq. (9). For $`x=z=0`$ it gives $`r_{0,0}=\mathrm{Tr}\,\rho=1`$. Since $`\rho`$ and $`P(x,z)`$ are Hermitian, $`r_{x,z}`$ is real, and the code keeps the real part of the rotated transform, which removes only rounding.

The transform is computed in place in $`n`$ stages. Starting from $`f^{(0)}=D_x`$, stage $`k`$ combines the two entries whose indices differ only in bit $`k`$: for every $`b`$ with $`b_k=0`$,

```math
f^{(k+1)}(b)=f^{(k)}(b)+f^{(k)}(b+2^{k}),\qquad f^{(k+1)}(b+2^{k})=f^{(k)}(b)-f^{(k)}(b+2^{k}).
```

(T2)

Stage $`k`$ applies the character $`(-1)^{b_kz_k}`$ of one bit, so $`f^{(n)}=\widehat D_x`$ after $`n\,d/2`$ butterflies. One transform per mask yields the whole spectrum in $`O(n4^{n})`$ operations instead of the $`O(8^{n})`$ of a string-by-string sum. The public `pauli_blocks` hands the signed row $`r_{x,\cdot}`$ of one mask at a time to a user callback, so that the spectrum, $`8\cdot4^{n}`$ bytes, is never stored; it needs one complex array of length $`d`$ and one real row, $`24\cdot2^{n}`$ bytes.

### 1.2 Paired half blocks

This subsection derives the coefficients behind Algorithm 1. The family $`x=0`$ has no pivot and is transformed at full length; its transform is real, and $`r_{0,z}=\widehat D_0(z)`$ are the expectation values of the $`Z`$ strings, including $`r_{0,0}=1`$. For $`x\neq0`$, let the pivot $`q`$, the set $`K`$ and the reduced masks $`b'`$ and $`z'`$ be those of Section 4.3. The code takes for $`q`$ the lowest set bit of $`x`$, so that $`K`$ consists of runs of $`2^{q}`$ consecutive indices. Since $`x_q=1`$, the map $`b\mapsto b\oplus x`$ takes $`K`$ onto its complement, and $`(-1)^{(b\oplus x)\cdot z}=(-1)^{b\cdot z}(-1)^{|x\wedge z|}`$, so that Eq. (12) gives

```math
\widehat D_x(z)=\sum_{b\in K}(-1)^{b\cdot z}\bigl[D_x(b)+(-1)^{|x\wedge z|}\,\overline{D_x(b)}\bigr].
```

Because $`b_q=0`$ on $`K`$, $`b\cdot z=b'\cdot z'`$ does not depend on $`z_q`$. The bracket is $`2\mathrm{Re}\,D_x(b)`$ when $`|x\wedge z|`$ is even and $`2\mathrm i\mathrm{Im}\,D_x(b)`$ when it is odd, and the half transform $`h_x`$ of Eq. (13) and the phase of Eq. (10) then give

```math
r_{x,z}=(-1)^{|x\wedge z|/2}\,2\mathrm{Re}\,h_x(z')\quad\text{for even }|x\wedge z|,
```

(T3)

```math
r_{x,z}=-(-1)^{(|x\wedge z|-1)/2}\,2\mathrm{Im}\,h_x(z')\quad\text{for odd }|x\wedge z|.
```

(T4)

The two masks $`z`$ with the same $`z'`$ differ only in $`z_q`$, so their counts $`|x\wedge z|`$ differ by one, and each entry $`h_x(z')`$ gives one even and one odd string. The two strings have the same weight, $`1+|x'\vee z'|`$ with $`x'`$ the mask $`x`$ with bit $`q`$ deleted, because qubit $`q`$ carries $`X`$ or $`Y`$ whatever $`z_q`$ is. Squaring Eqs. (T3) and (T4) gives the family sums

```math
\sum_zr_{x,z}^{2}=4\sum_{z'}|h_x(z')|^{2},\qquad
S_x=16\sum_{z'}\bigl[(\mathrm{Re}\,h_x(z'))^{4}+(\mathrm{Im}\,h_x(z'))^{4}\bigr],
```

(T5)

while the family $`x=0`$ contributes $`\sum_z\widehat D_0(z)^{2}`$ and $`S_0=\sum_z\widehat D_0(z)^{4}`$ with no factor. Summing over all families and dividing by $`d`$ gives the purity $`U`$ of Eq. (2) and the fourth moment $`F`$ of Eq. (3), the sums that Algorithm 1 accumulates.

The implementation in `moments` also bins the fourth powers by Pauli weight, $`|z|`$ for the family $`x=0`$ and $`1+|x'\vee z'|`$ for the two strings behind each pair $`a_{z'}`$, $`c_{z'}`$, and returns the binned sums, divided by $`d`$, as `Moments::weight_fourth`. Each mask $`x\neq0`$ costs $`(n-1)d/4`$ complex butterflies instead of the $`n\,d/2`$ of the signed row of `pauli_blocks`, a fraction $`(n-1)/(2n)`$ that approaches one half for large $`n`$. The workspace of a worker is one complex array of length $`d/2`$, $`8\cdot2^{n}`$ bytes, plus $`n+2`$ accumulators; the real array of the family $`x=0`$ has the same size and is released before the half block is allocated.

### 1.3 Threads and the scalar kernel

`moments(state, threads)` splits the masks into contiguous ranges, one per worker, and adds the partial sums at the end, so that the values returned for different worker counts agree to rounding. A positive `threads` is capped at $`d`$, and `threads=0` takes the number of CPUs available to the process but at most $`\max(1,d/256)`$. This default keeps registers of up to eight qubits on one worker, where starting threads can cost more than the whole call (§[3.6](#36-scope-of-the-comparisons)). The scalar kernel of `fourth_moment` keeps the paired half blocks, merges radix-4 and radix-8 stages, accumulates the fourth powers in the last stage instead of storing the transform, and uses half-length real transforms for real input. Its workers take tasks from an atomic counter, and the partial sums are added in task order with Neumaier compensation, so that the returned value does not depend on the number of workers. The test suite compares both kernels with the $`O(8^{n})`$ enumeration of `reference_moments`.

## 2. Tensor-network estimators and error control

This appendix states what the estimators of Section 5 compute, how their uncertainties are formed, and which errors they leave out.

### 2.1 Storage, truncation and ground states

MagicQ stores a site tensor $`A[a,s,b]`$ in the order (left bond, physical, right bond) of `SiteTensor`, and an MPO site tensor with the physical index ket $`+\,2\cdot`$bra; sites are numbered from 0. `MPS::apply` contracts a two-site gate with the physical legs of two neighbouring site tensors and splits the result by a singular value decomposition, as in the time-evolving block decimation of Refs. [3, 4], and `xxz_step` supplies the second-order Trotter–Suzuki step [5, 6] of the XXZ chain. The rule `Truncation` keeps at most `max_bond` singular values, the limit $`\chi`$ of Section 5.1, with zero meaning no limit, and its field `cutoff` is the largest relative discarded squared singular weight allowed before the limit applies. `EvolutionInfo` reports the largest bond and the sum of the locally discarded squared weights.

`dmrg` optimizes two neighbouring tensors with a Krylov eigensolver [7] applied to the effective Hamiltonian, which is never stored as a matrix, and splits the pair under the limit $`\chi`$. Hamiltonians are operator MPOs, in the finite-automaton form of Refs. [8, 9] for the XXZ and Ising chains or built from a sum of Pauli strings by `OperatorMPO::pauli_sum`. `GroundState` reports the energy of every sweep, the largest residual $`\lVert H_{\mathrm{eff}}\Theta-E\Theta\rVert`$ of the local problems, the weight discarded in the last sweep and the flag `sweep_converged`.

### 2.2 Pauli sampling and replica contraction

For a pure state of $`N`$ sites, $`\Xi_P=r_P^{2}/d`$ is a probability distribution over the $`4^{N}`$ strings, because $`\sum_P\Xi_P=U=1`$, and $`F=\sum_P\Xi_Pr_P^{2}`$. An MPS allows exact and independent draws from $`\Xi`$, one site at a time from conditional probabilities obtained by local contractions, at a cost $`O(N\chi^{3})`$ per string [10, 11]. Because the draws are independent, unlike the correlated samples of a Pauli–Markov chain [12], concentration bounds for independent variables apply. `MPS::sample_sre2` discards every draw of the identity string, whose contribution is known exactly, and so draws $`K`$ strings from $`\Xi`$ conditioned on $`P\neq I`$. Let $`a=2^{-N}`$ be the probability of the identity, and let $`\hat\mu`$ and $`s`$ be the sample mean and the sample standard deviation of $`Y=r_P^{2}\in[0,1]`$ over these draws. The call returns

```math
\widehat F=a+(1-a)\,\hat\mu,\qquad \widehat M_2=-\log_2\widehat F,
```

(T6)

with the standard error $`(1-a)\,s/(\sqrt K\,\widehat F\ln2)`$, the first-order propagation of the standard error $`s/\sqrt K`$ of $`\hat\mu`$ through the logarithm. Hoeffding's inequality [13] for independent variables in $`[0,1]`$ gives $`|\hat\mu-\mu|<\epsilon=\sqrt{\ln40/(2K)}`$ with probability at least $`0.95`$, where $`\mu`$ is the conditional mean, without any further assumption on the distribution of $`Y`$, so the interval remains valid when rare strings with large $`r_P^{2}`$ have not been drawn. With $`\mu_\pm=\mathrm{clip}(\hat\mu\pm\epsilon,0,1)`$, where $`\mathrm{clip}(y,l,u)=\min(u,\max(l,y))`$, and $`F_\pm=a+(1-a)\mu_\pm`$, the fields `lower_95` and `upper_95` are $`-\log_2F_{+}`$ and $`-\log_2F_{-}`$. Since $`F_{-}\ge a`$, the upper end never exceeds $`N`$, even when $`\mu_{-}=0`$. `sample_sre1`, for the Shannon-type $`M_1`$, and `MPS::bell_magic` return a mean and a standard error only.

For integer orders the sum over strings can be carried out site by site without sampling: $`\sum_Pr_P^{4}`$ is a contraction of four copies of the density operator joined at each site by the sum over the four Pauli matrices [14]. `MPO::replica_moments` performs this contraction for a pure or mixed chain and returns the `Moments` of the stored tensors, exact up to rounding, and `prefix_moments` returns them for every left block in one sweep. For an MPO of bond dimension $`D`$ the time is $`O(ND^{5})`$ and the workspace $`O(D^{4})`$. The MPO of a pure state of bond dimension $`\chi`$, produced by `MPO::pure`, has $`D\le\chi^{2}`$, so the same contraction costs $`O(N\chi^{10})`$ time and $`O(\chi^{8})`$ workspace. The argument `max_elements` caps the workspace, and the call throws rather than truncate when the cap would be exceeded.

The witness of a block of $`\ell`$ sites can also be sampled, which avoids the $`D^{4}`$ workspace. `MPO::sample_witness2` traces out the sites beyond the block and brings the Pauli MPS [15] of the real coefficients $`c_P=\mathrm{Tr}(\rho_AP)`$ to canonical form in $`O(\ell D^{3})`$, which gives $`Z=\sum_Pc_P^{2}=2^{\ell}U`$, and hence the purity, exactly. It then draws $`K`$ strings, the identity included, with probability $`c_P^{2}/Z`$ by the same conditional rule, in $`O(\ell D^{2})`$ each. The variable $`Y=c_P^{2}\in[0,1]`$ has the mean $`F/U`$, and the identity, with $`c_I^{2}=1`$ and probability $`1/Z`$, guarantees $`1/Z\le F/U\le1`$. Let $`\hat\mu`$ and $`s`$ be the raw sample mean and the sample standard deviation of $`Y`$, and let $`w(y)=2\log_2U-\log_2y`$, a decreasing map with $`\mathcal W_2=w(F/U)`$. The call returns the point estimate $`w(\mathrm{clip}(\hat\mu,1/Z,1))`$, the standard error $`s/(\sqrt K\,\hat\mu\ln2)`$ and the interval $`[w(y_{+}),w(y_{-})]`$ with

```math
y_\pm=\mathrm{clip}(\hat\mu\pm\epsilon,\,1/Z,\,1),
```

each end of the Hoeffding interval being clipped separately, so that both ends of the returned interval are finite. Whenever $`|\hat\mu-F/U|<\epsilon`$, which happens with probability at least 0.95, $`F/U`$ lies in $`[y_{-},y_{+}]`$, because it lies in $`[1/Z,1]`$ itself, and $`\mathcal W_2`$ lies in the returned interval. The raw mean $`\hat\mu`$ is unbiased for $`F/U`$, whereas the point estimate, the logarithm of a clipped mean, is in general biased.

### 2.3 Positivity and the scope of the uncertainties

All estimators assume that the stored operator is a density matrix. `MPO::pure`, `mixture` and `product` are positive by construction, the channels `depolarize`, `dephase`, `amplitude_damp` and `apply_kraus` are exact, and `apply` preserves positivity as long as no weight is discarded. When an operation discards a weight above $`10^{-24}`$, the library contracts the operator to a dense matrix and checks Hermiticity, unit trace and positivity, which it can do for at most eight sites; beyond that the call throws and leaves the state unchanged. `MPO::from_verified_tensors` checks the shapes of the tensors and the unit trace but not positivity, which remains the responsibility of the caller.

The standard errors and intervals of §[2.2](#22-pauli-sampling-and-replica-contraction) describe the statistical error of independent draws from the stored tensors, and an exact contraction is exact for the same tensors. Neither covers a difference between the stored and the intended state, caused by the bond-dimension limit, an unconverged DMRG run or an operator that is not positive; such a bias is diagnosed separately, as in Section 5.4. Discarded weights, DMRG residuals and empirical convergence tests indicate it but do not bound it.

## 3. Numerical validation and benchmark protocol

This appendix specifies the methods, ensembles and parameters behind Sections 6 and 7, the checks that do not rely on the published figures, and the conditions under which the timings were taken. The data are in `applications/data` of the release, except those of Fig. 7(b) (§[3.4](#34-entanglement-asymmetry)) and of the additional timing run behind Fig. 8 and Table 2 (§[3.5](#35-benchmark-protocol)), which are supplied with this article.

### 3.1 Reference data and reproducibility

The reference values are digitized from the published figures, as the centres of markers or vertices in their vector graphics, because no raw data of the sources were available. No error quoted below includes this digitization uncertainty, which was not quantified. The production runs used GCC 13.2 on AMD EPYC nodes, driven by `applications/run_studies.sh`, except Fig. 7(b) (§[3.4](#34-entanglement-asymmetry)), and the printed outputs come from a release build on an Apple M4. Because the random streams of `std::uniform_int_distribution`, `std::normal_distribution` and `std::discrete_distribution` differ between standard libraries, and because compilers differ in the order in which `haar_charge_gate` draws the real and imaginary parts of a complex Gaussian entry, an order that the C++ standard leaves unspecified, a seed reproduces individual samples only with the same library and compiler, and only ensemble statistics are comparable across platforms. For example, `magicq_diffusion 8 255 4100 open-sublayers` prints $`M_2=1.22`$ at $`t=0`$ with Apple clang and libc++, as in the article, and 1.40 with GCC and libstdc++.

### 3.2 Ising ring

Reference [16] exchanges the roles of $`X`$ and $`Z`$, which a Hadamard on every site undoes without changing $`M_2`$. In the free chain [17, 18] the Jordan–Wigner map turns a Pauli string into a product of Majorana operators labelled by two subsets $`A`$ and $`B`$ of the sites, and Wick's theorem gives $`\langle P_{A,B}\rangle^{2}=\det(G_{A,B})^{2}`$, where $`G`$ is the real orthogonal covariance matrix of the ground state and $`G_{A,B}`$ its submatrix with rows $`A`$ and columns $`B`$. By the Cauchy–Binet formula the distribution $`\Xi`$ of §[2.2](#22-pauli-sampling-and-replica-contraction) factorizes: $`A`$ is uniform, and $`B`$ given $`A`$ follows the projection determinantal process with kernel $`G_A^{\mathsf T}G_A`$, which the sequential algorithm of Ref. [19] samples exactly. The product of its pivots is the score $`\det(G_{A,B})^{2}`$, and the mean score estimates $`F`$; if $`|A|>N/2`$, the complement is sampled. Building $`G`$ costs $`O(N^{3})`$ once and each draw at most $`N^{3}/2`$ multiplications. The 27 fields of Fig. 5 used the seeds 8101–8127.

Over these fields the difference from the digitized curve has a root mean square of $`9.5\times10^{-5}`$ and a largest value of $`2.1\times10^{-4}`$, at $`h=1.06`$, comparable to the standard errors of $`1.6\times10^{-5}`$ to $`1.4\times10^{-4}`$, so the agreement is at the level of the plotting precision. Two checks do not use the digitized curve: dense enumeration at $`N=14`$ agrees with the sampler to $`7.6\times10^{-5}`$ rms, and the Kramers–Wannier duality $`F(1/h)=F(h)`$ holds to $`2\times10^{-12}`$ in the exact values and within errors in the sampled ones. Rings of 28 and 32 sites, with $`2\times10^{6}`$ draws per field, keep the maximum at $`h=1`$, where it grows from $`0.289807(136)`$ at $`N=20`$ to $`0.294560(115)`$ and $`0.296175(124)`$. No fit in $`N`$ is made. The relative variance of the score per draw at $`h=1`$ is 7.4, 20.6 and 31.7 at the three sizes, so the number of draws needed for a given relative error grows with $`N`$.

### 3.3 Charge-conserving circuits

At early times the average over gates and over Haar-random product initial states is taken exactly. The fourth moment is $`F=\mathrm{Tr}[\rho^{\otimes4}\Lambda^{\otimes N}]`$ with a local operator $`\Lambda`$ built from the four Pauli matrices. The averaged Haar qubit is the projector on the symmetric subspace of four copies divided by 5, and the four-replica average of a charge-conserving gate is the projector on the charge-resolved permutations, which leaves 70 of the $`2^{8}`$ local basis elements. After $`k=0`$ and 1 sublayers the annealed density is a scalar contraction; after $`k=2`$ and 3 it follows from the leading eigenvalue of a linear map of dimension 70 or 4900, applied without assembling it and found by power iteration to a relative residual of $`10^{-12}`$. Then $`m_2^{A}`$ is $`-\tfrac12\log_2`$ of the scalar or eigenvalue of a two-site cell, or $`-\log_2`$ of the one-site value at $`k=0`$. Each further sublayer multiplies the dimension by 70, so `annealed_brickwork_onset()` stops at three sublayers, where it has no sampling error, truncation or finite size. The first published marker agrees with the transfer value to $`2\times10^{-6}`$. Rings of 8 and 10 sites, sampled over $`2\times10^{5}`$ and $`10^{5}`$ circuits by `magicq_onset_check`, agree with the transfer values within one standard error for $`k\le2`$ and lie 15 and 13 standard errors below the marker at $`k=2`$.

At late times `sample_fourth_blocks(state, draws, seed)` evaluates $`F`$ of Eq. (11) from a random subset of families drawn without replacement, always including $`x=0`$, and is exact when all families are drawn; otherwise the estimate of $`F`$ is unbiased, but its logarithm may be biased. The gates come from `haar_charge_gate`. The initial state is a product of the real states $`\sqrt{(1+z_j)/2}\,|0\rangle+\sqrt{(1-z_j)/2}\,|1\rangle`$ with $`z_j=2\min\bigl(\tfrac12,\max(-\tfrac12,\eta_j)\bigr)`$, where $`\eta`$ is a zero-mean Gaussian field with $`\langle\eta_i\eta_j\rangle=0.04\,\mathrm e^{-(i-j)^{2}/32}`$. Since the source states neither the boundary condition nor the unit of its time axis, three readings were computed, open chains with time in sublayers and rings with time in sublayers or in periods, each with 80 circuits of the seeds 4100–4179. The plateau window and the pairing within each circuit are choices of this work, $`1/\Delta`$ is formed only where $`\Delta`$ exceeds two standard errors, and the asymmetric error bars of Fig. 6(b) are those of $`\Delta`$ mapped through $`1/\Delta`$. Against the nine digitized markers the root mean square difference of $`1/\Delta`$ is $`0.036`$, $`0.32`$ and $`6.8`$ for the three readings. In the first reading our gap is smaller than the published one by $`0.44`$ and $`0.37`$ at $`t=1`$ and 2, 4.6 and 4.1 standard errors, and larger by $`0.22`$ at $`t=9`$, 2.3 standard errors.

Runs to 192 sublayers show no power-law window at $`N=16`$: the local slope runs from $`-0.4`$ to $`-3`$, and between 48 and 96 sublayers the gap halves about every 16 sublayers. No exponent is fitted. At $`N=24`$, with 128 sampled families, the relative error of $`F`$ reaches $`0.56`$, too large for a reliable entropy.

### 3.4 Entanglement asymmetry

Both $`P_A`$ and $`C_A`$ are expectation values in two copies, $`\mathrm{Tr}[(\rho\otimes\rho)O]`$, so MagicQ evolves the operators $`O_P`$ and $`O_C`$ in the Heisenberg picture, following Appendix A of Ref. [20] and Ref. [21]. The Haar average of a gate on two copies is a real symmetric $`36\times36`$ projector of rank 16, independent of the distance between the sites, and six two-copy basis states of a site carry all the weight, so the operators are tensor trains of physical dimension 6. A long-range gate is applied with swaps, $`2(j-i-1)+1`$ two-site updates, each followed by a Schmidt decomposition that keeps at most $`\chi`$ weights and drops those below a fraction $`\epsilon`$ of their sum; the class `EdgeReplica` reports the largest weight discarded by one update. One pair of evolved trains is contracted with all nine initial states, so differences between tilts are paired within each geometry. Besides the TFS, Ref. [20] uses the tilted Néel state (TNS), $`b=0101\cdots`$, and the tilted domain wall (TDWS), with the left half of $`b`$ equal to 0 and the right half to 1, both rotated as $`\prod_i\mathrm e^{-\mathrm i\theta Y_i/2}|b\rangle`$. The source leaves open whether the weight $`|i-j|^{-\alpha}`$ belongs to a pair or to a distance and whether pairs may repeat. MagicQ weights pairs and draws with replacement, which changes the nearest-neighbour probability by 0.1% at $`\alpha=5`$ but by 4% at $`\alpha=1.5`$. A dense check on six sites with 20000 sampled Haar circuits agrees with the twirled trains within 0.4 to 1.7 standard errors.

Figure 7 uses 8 geometries, seeds 731–738, with $`\chi=1200`$ in panel (a); the unweighted trains at $`\alpha=1.5`$ below use them with $`\chi=48`$, 96 and 128; a baseline uses 50 geometries, seeds 731–780, at $`\chi=48`$. Errors are delete-one-geometry jackknife errors [22, 23, 24]. At $`\alpha=5`$ the results for $`\chi=48`$ and 1200 differ by $`1.4\times10^{-4}`$ rms on these geometries, and the largest discarded fraction at $`\chi=1200`$ is $`1.4\times10^{-9}`$. The baseline reproduces the equality of the TFS and TDWS curves and the absence of crossings for the TNS, but lies below the digitized values at 96% of the 180 points, with a root mean square of $`0.029`$ for the TFS. Shifting the published curves by one layer reduces the rms to $`0.003`$–$`0.010`$, so the published decay is delayed by about one layer relative to ours. With paired errors, the TFS difference between the tilts $`0.2\pi`$ and $`0.3\pi`$ at $`t=20`$ is $`0.0289(12)`$, against an error of 0.0029 in quadrature. The first sustained crossings of the TFS pairs $`(0.2,0.3)`$, $`(0.2,0.4)`$ and $`(0.3,0.4)`$, in units of $`\pi`$, occur after 15, 11 and 8 layers, against 16, 11 and 9 in the digitized curves.

At $`\alpha=1.5`$ the bond dimension of these trains is the limit. At $`\chi=48`$ the largest discarded fraction reaches $`8\times10^{-3}`$, and the results for $`\chi=96`$ and 128 differ by up to $`5.3\times10^{-3}`$. The unconverged trains give crossings after 7, 6 and 5 layers, one layer later than in the source, and for the TDWS the paired differences at $`\chi=128`$ and $`t=12`$ are only $`0.0018(4)`$, $`0.0035(8)`$ and $`0.0018(5)`$, too small to support an ordered reading at this bond dimension.

The companion calculation of Fig. 7(b), supplied with this article as a separate archive, works as follows. With $`u=\cos^{2}(\theta/2)`$ and $`d=1-u`$, the six basis states of a site have the TFS weights $`w=(u^{2},ud,ud,ud,ud,d^{2})`$, which depend only on the number of ones among its four ket and bra indices. The averaged gates and the swaps conserve this number summed over their two sites and hence commute with $`D^{\otimes N}`$, where $`D=\mathrm{diag}(\sqrt{w})`$. Evolving $`D^{\otimes N}O`$ and contracting with $`(\sqrt{w})^{\otimes N}`$ is therefore exact without truncation, while each Schmidt truncation acts in a norm weighted by the initial state. The trains are split into charge-difference sectors, $`Q`$ being the summed ket-minus-bra charge of the first copy, and with the sector contributions $`P_Q`$ one has $`P_A=P_0+2P_1+2P_2`$ and $`C_A=2(P_1+P_2)`$; the limit $`\chi`$ applies to each sector separately. At $`\epsilon=10^{-14}`$ and every layer, the increments from $`\chi=64`$ to 128 and from 128 to 256, at most $`8.6\times10^{-5}`$ and $`3.1\times10^{-5}`$, lie below $`\max(10^{-4},\,0.01\,(\Delta S_A)_{\chi=256})`$ and decrease with $`\ln\chi`$. Applying the gates in reverse order to the charge-projected $`(\sqrt{w})^{\otimes N}`$ meets this tolerance at $`t=6`$ and 12, in its own last increment and against the main result. On one geometry at $`\chi=128`$, the thresholds $`10^{-12}`$ and $`10^{-16}`$ and a second linear-algebra backend change $`\Delta S_A`$ by at most $`4\times10^{-7}`$.

### 3.5 Benchmark protocol

The archived benchmarks, whose data are released with MagicQ v0, ran on an Apple M4 (macOS 26.3, arm64, Apple clang 17.0.0, Python 3.14.2, NumPy 2.3.5) and on an AMD EPYC 7H12 (Linux 3.10, x86-64, GCC 13.2.0, Python 3.10.12, NumPy 2.2.6), both with Qiskit 2.3.0, Qiskit Aer 0.17.2, Julia 1.12.4 and HadaMAG.jl 0.1.0. The library and its drivers were compiled in the CMake `Release` configuration without fast-math options. The EPYC runs used allocations of a shared Slurm partition; the worker count was pinned, but the nodes were not reserved, so cache and memory-bandwidth pressure from other jobs was not controlled. The dense and specialist drivers run every cell, one program on one input with one worker count, in a fresh process, make untimed warm-up and calibration calls and take seven timed samples, each the mean over a batch of calls lasting about ten milliseconds and at most 256 calls. The Aer comparison uses seven single calls instead, and the tensor-network cost benchmarks time one call in each of three fresh processes. Each suite was started three times with the cells in a new random order, and a printed time of these suites is the median of the first sweep, never the best sample. A ratio is given as the smallest and the largest of the three paired ratios of medians. It counts for one program only when its whole range lies on one side of one, and a range that contains one is a tie. The repeated comparisons comprise 320 cells against another program, 108 among kernel variants and 22 internal comparisons.

Figure 8 and Table 2 come from an additional comparison on the EPYC, for which MagicQ was built from commit [`577a770`](https://github.com/MagicQ-Project/MagicQ/commit/577a770b39f9cd2845a39f413581572159d43464) of the repository, whose library sources are those of release 0.1.1 apart from the version number, with GCC 13.2.0 in the `Release` configuration and without fast-math or processor-specific options. In this commit, unlike release v0, `fourth_moment` reads the amplitudes of a complex state vector in place instead of an expanded copy and applies the transform stages that span cache blocks strip by strip, which changes only the order in which the fourth powers are added. In an earlier run with a benchmark build that predates it, MagicQ took 321 s at $`n=18`$ and HadaMAG.jl 309 s, medians of three calls. The other programs were Qiskit 2.3.0, NumPy 2.2.6 and HadaMAG.jl 0.1.0 under Julia 1.12.4 with its native x86 transform. Every computation was pinned to one core and every runtime limited to one thread; larger allocations only provided memory. The inputs of $`n=4`$ to 18 qubits were written once, and every program read the same bytes. The clock covers the complete public call that returns the pure-state $`M_2`$, logarithm included, or the mixed-state $`F`$, for HadaMAG.jl the call `SRE(state, 2)` with its serial CPU backend; reading the input, importing, compiling and warming up are not timed. Before timing a size, MagicQ, Qiskit and NumPy made one complete untimed call and HadaMAG.jl two, one for compilation and warm-up and one to choose the batch size.

Up to $`n=12`$, each of three independent repetitions on separate nodes ran the cells in a shuffled order, MagicQ, Qiskit and NumPy in a fresh process per cell and HadaMAG.jl in one fresh Julia process that collected garbage before each input, and took seven samples per cell, each the mean over a batch of at most 256 calls; a repetition contributes the median of its seven samples. From $`n=14`$, every cell ran in a fresh process and each repetition timed one complete call. All values up to $`n=12`$ and the pure-state values of MagicQ and HadaMAG.jl at every size come from the same three repetitions; the other values from $`n=14`$ come from separate runs of three repetitions on the same inputs with the same protocol. NumPy is represented at each size by the fastest of the implementations run there, the tensorized decomposition and the paired transform with tiles of 64 or 256 amplitudes, judged by the median of their three values; the decomposition is chosen at $`n=4`$ and 6 and the paired transform from $`n=8`$. Qiskit materializes the Pauli decomposition, and memory limited it to $`n\le14`$; the NumPy decomposition was run up to $`n=14`$ and the paired NumPy transforms up to $`n=16`$. A dense mixed input occupies 64 GiB at $`n=16`$ and 1 TiB at $`n=18`$, a size that this single-node comparison did not include.

The figure plots the median of the three values with bars spanning them, which are not confidence intervals, and the factors quoted in Section 7 are ratios of these medians. The samples, inputs and drivers of this comparison, with those of the earlier run, are not part of the MagicQ repository and are supplied with this article as the archive `MagicQ_performance_benchmarks.zip`. The commands

```shell
$ git clone https://github.com/MagicQ-Project/MagicQ.git
$ cd MagicQ
$ git checkout 577a770b39f9cd2845a39f413581572159d43464
```

obtain the timed version of the library, which the `cmake` commands of Section 2 then build in place of the release.

### 3.6 Scope of the comparisons

**Dense fourth moment.** The archived dense suite builds its inputs in the same way, from seeded normalized vectors $`|a\rangle`$ and $`|b\rangle`$ of length $`2^{n}`$, the pure input being $`|a\rangle`$ and the mixed input $`0.37\,|a\rangle\langle a|+0.63\,|b\rangle\langle b|`$, and times them with one and four workers on both processors; its values of $`F`$ agree to a relative $`3\times10^{-14}`$. Its baselines, like those of Fig. 8, are `SparsePauliOp.from_operator` of Qiskit [25] with zero tolerances, a compiled form of the tensorized decomposition of Ref. [26], followed by a sum of fourth powers; the same recursion written with NumPy [27]; and a NumPy implementation of the XOR transform [1] with the pairing of Section 4.3. The fastest NumPy variant of each cell is selected after the fact, which favours the baselines, whereas the task, one scalar, favours MagicQ against the programs that return the whole spectrum. Against the paired transform, the same algorithm, MagicQ is faster by factors of 12.8 to 23.0 on one worker and 17.4 to 51.4 on four at 14 and 16 qubits. Starting the threads of a call costs about 0.025 ms on the M4 and 0.05 to 0.29 ms on the EPYC, more than a whole one-worker call at small $`n`$. For the pure-state `fourth_moment`, four workers were slower than one in every sweep through $`n=8`$ and faster from $`n=9`$ on both processors, and at $`n=12`$ they shortened the call by factors of 2.95 to 3.72. With four threads Qiskit is faster in 8 of the 26 cells, at $`n=3`$ and 5 for both inputs and on both processors, where starting the threads costs more than the whole Qiskit call.

**Specialist code.** In the archived suite, HadaMAG.jl [28] 0.1.0, upstream revision `68309e7`, was timed through the call `SRE(state, 2; backend)` with its CPU backends `:serial` and `:threads`, and MagicQ through `-log2(fourth_moment(state, threads))`, both for the exact pure-state $`M_2`$. Both read the same file, compilation, import and one complete call precede the timed samples, and the values of $`F`$ agree to a relative $`7\times10^{-15}`$. HadaMAG 0.1.0 selects its bundled native transform only on x86 processors, so only the EPYC comparison is like-for-like; on the M4 it runs its Julia transform, and a native build there was not measured. On one EPYC worker MagicQ is faster by factors of 1.8 to 3.0, and over all cells it is faster in every sweep in 11 of the 12 cells on the EPYC and in 11 on the M4. HadaMAG is faster in the EPYC cell of six qubits with four workers, with $`t_{\mathrm{HadaMAG}}/t_{\text{MagicQ}}`$ of 0.07 to 0.41, because forcing four workers onto 64 amplitudes, a choice that `threads=0` avoids, raises the MagicQ time from 0.00618 ms on one worker to 0.361 ms. The same cell on the M4 is a tie, 0.98–1.27.

**Tensor networks.** The preparation comparison alternates layers of $`R_x`$ and $`R_z`$ rotations with CNOT layers on alternating bonds, on open chains of $`N=16`$, 40, 80 and 120 sites, and returns the block of the leftmost $`\ell=4`$ or 7 sites. MagicQ runs `MPS::product`, `apply` and `reduced`, and Qiskit Aer [29] its `matrix_product_state` method in double precision with one thread. Both receive the same gate file, the limit $`\chi=128`$ and a threshold of $`10^{-13}`$, neither of which acts at depths 4 and 8. The clock covers the complete call on each side, including Aer's job submission, and the density matrices agree to $`8.1\times10^{-11}`$ in Frobenius norm. For $`\ell=4`$, MagicQ is faster at depth 4 by factors of 4.5 to 7.6 in every sweep on both processors; at depth 8 the ratio falls with $`N`$, and Aer is faster in every sweep at 80 and 120 sites, with $`t_{\mathrm{Aer}}/t_{\text{MagicQ}}`$ of 0.88 to 0.99. For $`\ell=7`$ the pattern holds as well, except that two M4 cells at depth 4 have ranges, 6.35–17.9 and 2.50–4.96, that the EPYC does not reproduce, and that on the EPYC Aer is also faster at depth 8 for 120 sites. In deeper circuits, 16 sites with 14 layers and 18 sites with 20 layers, the limit $`\chi=64`$ acts, and Aer is faster and more accurate in both cells on both processors, with $`t_{\mathrm{Aer}}/t_{\text{MagicQ}}`$ of 0.28–0.30 and 0.69–0.72 on the M4 and 0.20–0.21 and 0.39–0.40 on the EPYC for 16 and 18 sites. On the M4, for 16 sites, MagicQ takes 42 ms and its block lies $`2.1\times10^{-3}`$ from the exact block in Frobenius norm, while Aer takes 12 ms at $`2.5\times10^{-11}`$; for 18 sites the distances are 0.040 and 0.0080. The truncated MagicQ block equals, to $`10^{-14}`$, an independent replay that truncates each acted bond of the full vector to its 64 largest singular values, so MagicQ performs the requested truncation literally. The archived cost benchmarks draw 1024 Pauli strings from pure states of 24 sites prepared by Clifford circuits with $`\chi=2`$ to 64, and the exact sweep prepares pure chains of 24 sites with $`\chi=2`$ to 7, writes them as operators of $`D=\chi^{2}`$, applies local depolarization with probability 0.0625 and times `MPO::prefix_moments(n, 7000000)` for $`n=24`$; at $`\chi=7`$ this sweep takes 14.9 s on the M4.

**Limits.** The comparisons cover CPU calls on the two listed processors, with one compiler on each, one or four workers and shared EPYC nodes. The MPI and GPU backends of HadaMAG, which reach sizes that MagicQ does not address, and other observables were not measured, memory use was not compared, and the general-purpose packages were used through their public interfaces for a task chosen by this work, without tuning.

## 4. Bias of the sampled pure-state $`M_2`$

This section is not part of the previous appendices. It expands the statement of Appendix A.2 of the article that the sampled $`\widehat M_2`$ of §2.2 is biased. With the notation of §2.2, let $`\sigma^{2}`$ be the variance of $`Y=r_P^{2}`$ under the conditional distribution. Then $`\widehat F=a+(1-a)\hat\mu`$ is unbiased, with variance $`(1-a)^{2}\sigma^{2}/K`$. Since $`-\log_2`$ is convex, Jensen's inequality gives $`\mathbb E\widehat M_2\ge M_2`$. Expanding $`-\log_2\widehat F`$ to second order about $`F`$ gives

```math
\mathbb E\widehat M_2-M_2\simeq\frac{\mathrm{Var}\,\widehat F}{2F^{2}\ln2}=\frac{(1-a)^{2}\sigma^{2}}{2KF^{2}\ln2}.
```

This bias falls as $`1/K`$, faster than the returned standard error $`(1-a)\,s/(\sqrt K\,\widehat F\ln2)`$, which falls as $`1/\sqrt K`$. The Hoeffding interval of §2.2 bounds $`\mu`$ directly and maps it monotonically to $`M_2`$, so it is not affected by this bias.

## References

1. X. Huang, H.-Z. Li, C. H. Lee and J.-X. Zhong, *Fast and exact approach for stabilizer Rényi entropy via the XOR-FWHT algorithm*, Phys. Rev. Research **8**, L042005 (2026), [doi:10.1103/f7ss-6tl1](https://doi.org/10.1103/f7ss-6tl1)
2. D. Gottesman, *Stabilizer codes and quantum error correction*, California Institute of Technology (1997)
3. G. Vidal, *Efficient classical simulation of slightly entangled quantum computations*, Phys. Rev. Lett. **91**, 147902 (2003), [doi:10.1103/physrevlett.91.147902](https://doi.org/10.1103/physrevlett.91.147902)
4. G. Vidal, *Efficient simulation of one-dimensional quantum many-body systems*, Phys. Rev. Lett. **93**, 040502 (2004), [doi:10.1103/physrevlett.93.040502](https://doi.org/10.1103/physrevlett.93.040502)
5. H. F. Trotter, *On the product of semi-groups of operators*, Proc. Am. Math. Soc. **10**, 545 (1959), [doi:10.1090/s0002-9939-1959-0108732-6](https://doi.org/10.1090/s0002-9939-1959-0108732-6)
6. M. Suzuki, *Generalized Trotter's formula and systematic approximants of exponential operators and inner derivations with applications to many-body problems*, Commun. Math. Phys. **51**, 183 (1976), [doi:10.1007/bf01609348](https://doi.org/10.1007/bf01609348)
7. C. Lanczos, *An iteration method for the solution of the eigenvalue problem of linear differential and integral operators*, J. Res. Natl. Bur. Stand. **45**, 255 (1950), [doi:10.6028/jres.045.026](https://doi.org/10.6028/jres.045.026)
8. I. P. McCulloch, *From density-matrix renormalization group to matrix product states*, J. Stat. Mech. **2007**, P10014 (2007), [doi:10.1088/1742-5468/2007/10/p10014](https://doi.org/10.1088/1742-5468/2007/10/p10014)
9. G. M. Crosswhite and D. Bacon, *Finite automata for caching in matrix product algorithms*, Phys. Rev. A **78**, 012356 (2008), [doi:10.1103/physreva.78.012356](https://doi.org/10.1103/physreva.78.012356)
10. A. J. Ferris and G. Vidal, *Perfect sampling with unitary tensor networks*, Phys. Rev. B **85**, 165146 (2012), [doi:10.1103/physrevb.85.165146](https://doi.org/10.1103/physrevb.85.165146)
11. G. Lami and M. Collura, *Nonstabilizerness via perfect Pauli sampling of matrix product states*, Phys. Rev. Lett. **131**, 180401 (2023), [doi:10.1103/PhysRevLett.131.180401](https://doi.org/10.1103/PhysRevLett.131.180401)
12. P. S. Tarabunga, E. Tirrito, T. Chanda and M. Dalmonte, *Many-body magic via Pauli-Markov chains—from criticality to gauge theories*, PRX Quantum **4**, 040317 (2023), [doi:10.1103/prxquantum.4.040317](https://doi.org/10.1103/prxquantum.4.040317)
13. W. Hoeffding, *Probability inequalities for sums of bounded random variables*, J. Am. Stat. Assoc. **58**, 13 (1963), [doi:10.1080/01621459.1963.10500830](https://doi.org/10.1080/01621459.1963.10500830)
14. T. Haug and L. Piroli, *Quantifying nonstabilizerness of matrix product states*, Phys. Rev. B **107**, 035148 (2023), [doi:10.1103/physrevb.107.035148](https://doi.org/10.1103/physrevb.107.035148)
15. P. S. Tarabunga, E. Tirrito, M. C. Bañuls and M. Dalmonte, *Nonstabilizerness via matrix product states in the Pauli basis*, Phys. Rev. Lett. **133**, 010601 (2024), [doi:10.1103/physrevlett.133.010601](https://doi.org/10.1103/physrevlett.133.010601)
16. Z. Liu and B. K. Clark, *Non-equilibrium quantum Monte Carlo algorithm for stabilizer Rényi entropy in spin systems*, Phys. Rev. B **111**, 085144 (2025), [doi:10.1103/PhysRevB.111.085144](https://doi.org/10.1103/PhysRevB.111.085144)
17. E. Lieb, T. Schultz and D. Mattis, *Two soluble models of an antiferromagnetic chain*, Ann. Phys. **16**, 407 (1961), [doi:10.1016/0003-4916(61)90115-4](https://doi.org/10.1016/0003-4916(61)90115-4)
18. P. Pfeuty, *The one-dimensional Ising model with a transverse field*, Ann. Phys. **57**, 79 (1970), [doi:10.1016/0003-4916(70)90270-8](https://doi.org/10.1016/0003-4916(70)90270-8)
19. J. B. Hough, M. Krishnapur, Y. Peres and B. Virág, *Determinantal processes and independence*, Probab. Surv. **3**, 206 (2006), [doi:10.1214/154957806000000078](https://doi.org/10.1214/154957806000000078)
20. H.-Z. Li, C. H. Lee, S. Liu, S.-X. Zhang and J.-X. Zhong, *Quantum Mpemba effect in long-ranged U(1)-symmetric random circuits*, Phys. Rev. B **113**, 134310 (2026), [doi:10.1103/l4xx-plmv](https://doi.org/10.1103/l4xx-plmv)
21. X. Turkeshi, P. Calabrese and A. De Luca, *Quantum Mpemba effect in random circuits*, Phys. Rev. Lett. **135**, 040403 (2025), [doi:10.1103/5d6p-8d1b](https://doi.org/10.1103/5d6p-8d1b)
22. M. H. Quenouille, *Notes on bias in estimation*, Biometrika **43**, 353 (1956), [doi:10.1093/biomet/43.3-4.353](https://doi.org/10.1093/biomet/43.3-4.353)
23. J. W. Tukey, *Bias and confidence in not-quite large samples*, Ann. Math. Statist. **29**, 614 (1958), [doi:10.1214/aoms/1177706647](https://doi.org/10.1214/aoms/1177706647)
24. B. Efron and C. Stein, *The jackknife estimate of variance*, Ann. Statist. **9**, 586 (1981), [doi:10.1214/aos/1176345462](https://doi.org/10.1214/aos/1176345462)
25. A. Javadi-Abhari, M. Treinish, K. Krsulich, C. J. Wood, J. Lishman et al., *Quantum computing with Qiskit*, [arXiv:2405.08810](https://arxiv.org/abs/2405.08810) (2024)
26. L. Hantzko, L. Binkowski and S. Gupta, *Tensorized Pauli decomposition algorithm*, Phys. Scr. **99**, 085128 (2024), [doi:10.1088/1402-4896/ad6499](https://doi.org/10.1088/1402-4896/ad6499)
27. C. R. Harris, K. J. Millman, S. J. van der Walt, R. Gommers, P. Virtanen et al., *Array programming with NumPy*, Nature **585**, 357 (2020), [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
28. P. Sierant, J. Vallès-Muns and A. Garcia-Saez, *Computing quantum magic of state vectors*, Quantum **10**, 2059 (2026), [doi:10.22331/q-2026-04-10-2059](https://doi.org/10.22331/q-2026-04-10-2059)
29. Qiskit Aer developers, *Qiskit Aer, version 0.17.2* (2025)
