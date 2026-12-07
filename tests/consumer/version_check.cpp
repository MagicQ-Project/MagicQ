// An installed MagicQ describes one release: the version macros of the installed header
// must equal the version find_package(MagicQ) read from MagicQConfigVersion.cmake.
#include <cstring>
#include <iostream>
#include <magicq/version.hpp>

int main() {
    if (std::strcmp(MAGICQ_VERSION_STRING, MAGICQ_PACKAGE_VERSION) != 0) {
        std::cerr << "magicq/version.hpp says " << MAGICQ_VERSION_STRING
                  << " but the CMake package says " << MAGICQ_PACKAGE_VERSION << '\n';
        return 1;
    }
    std::cout << "MagicQ " << MAGICQ_VERSION_STRING << '\n';
}
