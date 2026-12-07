# Contributing to MagicQ

Thank you for helping to improve MagicQ. This guide covers issue reports, local checks, pull
requests and releases.

## Reporting a problem

Open an issue with the template that fits:

- **Bug report**: a crash, an exception, a failed build or installation, or an API that does
  not behave as documented.
- **Unexpected numerical result**: a value that disagrees with an analytic result, another
  implementation or a published figure.
- **Feature request**: a measure, model or interface you need.

Give the MagicQ version (`magicq.__version__`, `magicq::version`, or the output of
`git rev-parse HEAD` for a checkout), your operating system, compiler and CMake versions, and
the Python and NumPy versions if you use the Python module. Add the smallest program that
shows the problem. For a numerical report, also say what you compared against, which units you
used (bits or nats) and how precise the reference is. A value read from a published figure is
a digitized value, good only to plotting precision.

If a problem could affect the security of systems that run MagicQ, do not post the details
publicly. Open an issue that asks a maintainer for a private contact.

## Building and testing

The C++ library needs a C++17 compiler and CMake 3.15 or later, and builds offline:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
(cd build && ctest --output-on-failure)
```

With CMake 3.25 or later, the presets in `CMakePresets.json` configure, build and test in one
command:

```bash
cmake --workflow --preset core
```

`core` builds the library and the C++ tests. `release` builds everything that CI builds
natively. `asan-ubsan` runs the tests under AddressSanitizer and UndefinedBehaviorSanitizer
with GCC or Clang.

For the Python module, install it from the checkout and run the tests from the repository
root. The tests import the installed package, so reinstall after changing C++ or binding code.

```bash
python -m pip install ".[test]"
python -m pytest
```

CI runs `ruff check .` with the Ruff version pinned in `.github/workflows/python.yml`. The
documentation build is described at the top of `docs/conf.py`. It needs Doxygen, the installed
`magicq` package and `docs/requirements.txt`, and CI treats warnings as errors.

## Pull requests

- Keep each pull request to one topic, and explain why the change is needed.
- Add or update tests. C++ tests live in `tests` and are registered in `tests/CMakeLists.txt`;
  Python tests live in `tests/python`. Test a new measure against an analytic value or an
  independent implementation such as `reference_moments`.
- A change to the public API needs documentation and, where it applies, a Python binding.
- Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
- Format the C++ code you change with `clang-format`, which uses `.clang-format`. Do not
  reformat code you did not change. Python code must pass Ruff.
- The C++ build must work offline and depend on nothing beyond the vendored Eigen. Do not
  edit `third_party/eigen`.
- Archived results in `applications/data`, `benchmarks/data` and `docs/data` are kept
  byte-for-byte. Replace a file only together with the command that regenerates it and a
  changelog entry.
- State numerical claims precisely: say what was compared, at which precision, and whether a
  result is converged.
- Do not commit credentials, private data or build outputs. Distributions must not contain
  LaTeX sources, PDFs or the Slurm scripts in `hpc`, and the release checks reject them.

By submitting a contribution, you agree to license it under the [MIT License](LICENSE) of this
project.

## Releases

These steps are for maintainers.

1. Set the new version in `include/magicq/version.hpp`, the single version source.
2. In `CHANGELOG.md`, move the `[Unreleased]` entries to a section for the new version with
   its date, and update the comparison links at the bottom.
3. In `CITATION.cff`, set `version` and `date-released`, and remove `commit`, because a commit
   cannot record its own hash. Update the release status and the citation example in
   `README.md` to match.
4. Merge to `main`, then tag that commit `vMAJOR.MINOR.PATCH` and push the tag.
   `release.yml` checks that the tag matches `version.hpp`, builds and checks every
   distribution, and creates the GitHub Release. It uploads to TestPyPI or PyPI only when the
   repository variable `MAGICQ_PUBLISH_TESTPYPI` or `MAGICQ_PUBLISH_PYPI` is `true`.
