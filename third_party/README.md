# Eigen 5.0.1

The unmodified Eigen header directory and its license notices are bundled for offline builds. The MagicQ build uses C++ templates for complex matrix products, singular value decompositions and Hermitian eigensolvers. Eigen retains its upstream license terms, including the notices in `eigen/COPYING.README` and the individual file headers. [Eigen upstream](https://gitlab.com/libeigen/eigen/-/tree/5.0.1)

# License notices for the distributions

`licenses/` holds license texts and notices that the Python distributions must carry but that are not elsewhere in this repository. `pyproject.toml` lists them as license files, so the sdist and every wheel contain them, and the license expression of the package names their terms.

- `eigen-file-notices.txt` reproduces, verbatim, the notices in individual Eigen headers that are not among the texts in `eigen/COPYING.*`: the half-precision conversion in `Half.h`, `AlignedBox::transform`, the Intel code in `InverseSize4.h`, COLAMD and SuperLU. A native `cmake --install` also installs it, next to the Eigen license files.
- `nanobind-LICENSE` (BSD-3-Clause) and `robin-map-LICENSE` (MIT) come from nanobind 2.15.0 and its bundled robin-map. The Python build links nanobind statically into the extension module `magicq._core`, and nanobind compiles robin-map into it. Neither is stored here: nanobind comes from the build environment.
- `msvc-runtime-NOTICE.txt` covers `msvcp140.dll`, the Microsoft Visual C++ runtime that delvewheel copies into the Windows wheels.
