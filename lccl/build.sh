#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname -s)" in
  Darwin) output=liblccl.dylib ;;
  Linux) output=liblccl.so ;;
  *) echo 'LCCL supports Linux and macOS' >&2; exit 1 ;;
esac
"${CXX:-c++}" -O3 -shared -fPIC -std=c++17 -pthread -Wall -Wextra lccl.cpp -o "$output"
