#pragma once

// The single source of the MagicQ version. CMakeLists.txt reads the three numbers
// below for project(VERSION) and the package version file, pyproject.toml reads them
// for the wheel metadata, and the Python module reports MAGICQ_VERSION_STRING.
#define MAGICQ_VERSION_MAJOR 0
#define MAGICQ_VERSION_MINOR 1
#define MAGICQ_VERSION_PATCH 0

#define MAGICQ_VERSION_STRINGIFY_(value) #value
#define MAGICQ_VERSION_STRINGIFY(value) MAGICQ_VERSION_STRINGIFY_(value)
#define MAGICQ_VERSION_STRING                                                                    \
    MAGICQ_VERSION_STRINGIFY(MAGICQ_VERSION_MAJOR)                                               \
    "." MAGICQ_VERSION_STRINGIFY(MAGICQ_VERSION_MINOR) "." MAGICQ_VERSION_STRINGIFY(             \
        MAGICQ_VERSION_PATCH)
// Single integer for preprocessor comparisons, e.g. MAGICQ_VERSION >= 100 for 0.1.0.
#define MAGICQ_VERSION                                                                           \
    (MAGICQ_VERSION_MAJOR * 10000 + MAGICQ_VERSION_MINOR * 100 + MAGICQ_VERSION_PATCH)
