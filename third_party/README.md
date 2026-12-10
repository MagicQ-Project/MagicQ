# Eigen 5.0.1

The unmodified Eigen header directory and its license notices are bundled for offline builds. The MagicQ build uses C++ templates for complex matrix products, singular value decompositions and Hermitian eigensolvers. Eigen retains its upstream license terms, including the notices in `eigen/COPYING.README` and the individual file headers. [Eigen upstream](https://gitlab.com/libeigen/eigen/-/tree/5.0.1)

# License notices for the distributions

`licenses/` holds license texts and notices that the Python distributions must carry but that are not elsewhere in this repository. `pyproject.toml` lists them as license files, so the sdist and every wheel contain them. The license expression of the package names the terms of the code that MagicQ compiles; the runtime libraries that some wheels contain are described by their notices instead.

- `eigen-file-notices.txt` reproduces, verbatim, the notices in individual Eigen headers that are not among the texts in `eigen/COPYING.*`: the bfloat16 type in `BFloat16.h` (TensorFlow, Apache-2.0), the half-precision conversion in `Half.h`, `AlignedBox::transform`, the Intel code in `InverseSize4.h`, COLAMD, SuperLU, and three Intel bindings whose copyright lines differ from `eigen/COPYING.BSD`. It names the four of them that the MagicQ library compiles. A native `cmake --install` also installs it, next to the Eigen license files.
- `nanobind-LICENSE` (BSD-3-Clause) and `robin-map-LICENSE` (MIT) come from nanobind 2.15.0 and its bundled robin-map; the nanobind license is unchanged in 3.1.0, the version a build currently installs. The Python build links nanobind statically into the extension module `magicq._core`, and nanobind compiles robin-map into it. Neither is stored here: nanobind comes from the build environment.
- `nanobind-file-notices.txt` reproduces the notices of the nanobind files compiled into the extension module that name further copyright holders, as of nanobind 3.1.0.
- `msvc-runtime-NOTICE.txt` covers `msvcp140.dll`, the Microsoft Visual C++ runtime that delvewheel copies into the Windows wheels.
- `gcc-runtime-NOTICE.txt` covers `libstdc++` and `libgcc_s`, the GCC runtime libraries that auditwheel copies into the musllinux wheels, and contains the GCC Runtime Library Exception and the GPL version 3 as GCC distributes them.
