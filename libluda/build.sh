#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ $(uname -s) != Darwin ]]; then
    printf '#include "luda.h"\nint main(void) { return 0; }\n' | "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -fsyntax-only -x c -I. -
    echo 'luda.h C syntax check passed; Metal build requires macOS.'
    exit 0
fi
"${CXX:-clang++}" -std=c++17 -fobjc-arc -O2 -shared -framework Metal -framework Foundation \
    -mmacosx-version-min=11.0 -Wall -Wextra luda.mm -o libluda.dylib
