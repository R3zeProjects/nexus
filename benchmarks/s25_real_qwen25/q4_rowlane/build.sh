#!/usr/bin/env bash
# Build the standalone microbench. Do not patch or install titan_native.
set -euo pipefail
test "$#" -eq 4
repo=$(realpath "$1")
stock=$(realpath "$2")
installed=$(realpath "$3")
mkdir -p "$4"
out=$(realpath "$4")
here=$(cd -- "$(dirname -- "$0")" && pwd)
expected_worker=09677820772729dc5226a333efa18c7066cdc2baf2e651a572deb67b9fcbe971
expected_native=c9db7cef583efb71dad8863b5171e74d53b33770
test "$(git -C "$repo" rev-parse HEAD:titan_native)" = "$expected_native"
git -C "$repo" diff --exit-code HEAD -- titan_native
printf '%s  %s\n' "$expected_worker" "$installed" | sha256sum -c
cmp "$stock/nexus-titan" "$installed"
libs=(
  libtitan_numeric.a libtitan_weights.a libtitan_catalog.a
  libnext_source.a libnext_execution.a libnext_manifest.a libnext_routing.a
  libnext_ledger.a libnext_scalar.a
)
archives=()
for a in "${libs[@]}"; do archives+=("$stock/$a"); done
flags=(
  -std=c++23 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
  -Wshadow -Werror -fno-fast-math -ffp-contract=off -fstack-usage
  "-I$repo/titan_native/include" "-I$repo/titan_native"
)
"${CXX:-c++}" "${flags[@]}" -c "$here/rowlane.cpp" -o "$out/rowlane.o"
"${CXX:-c++}" "${flags[@]}" -c "$here/micro.cpp" -o "$out/micro.o"
"${CXX:-c++}" -pthread "$out/micro.o" "$out/rowlane.o" -Wl,--start-group "${archives[@]}" \
  -Wl,--end-group -o "$out/nexus-s25-q4-rowlane-micro"
sha256sum "$out/nexus-s25-q4-rowlane-micro"
