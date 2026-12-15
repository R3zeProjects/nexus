#!/usr/bin/env bash
# Standalone controls, using the published micro's unmodified candidate object and stock archives.
set -euo pipefail
test "$#" -eq 5
repo=$(realpath "$1")
stock=$(realpath "$2")
installed=$(realpath "$3")
old=$(realpath "$4")
mkdir -p "$5"
out=$(realpath "$5")
test "$out" != "$old"
here=$(cd -- "$(dirname -- "$0")" && pwd)
candidate="$here/../q4_rowlane"
expected_worker=09677820772729dc5226a333efa18c7066cdc2baf2e651a572deb67b9fcbe971
expected_native=c9db7cef583efb71dad8863b5171e74d53b33770
test "$(git -C "$repo" rev-parse HEAD:titan_native)" = "$expected_native"
git -C "$repo" diff --exit-code HEAD -- titan_native
printf '%s  %s\n' "$expected_worker" "$installed" | sha256sum -c
cmp "$stock/nexus-titan" "$installed"
printf '%s  %s\n' af9888f8ee705e4e73c113972bcea98a217cea42abf976dd1444238e873dd4ad "$candidate/rowlane.cpp" \
  505d4b595295eca6625952513217f589e92023aa8a42daf6f71e08ce79e0032a "$candidate/rowlane.hpp" \
  4734470c8870d4e4c4089c5b583ea00b603b7cec03366c615a22bd1af58cf7e5 "$candidate/micro.cpp" \
  8e135ce6576b504d33776d0f589834d369d6467dd3ea01c8dfc8d52e3b409bc3 "$old/rowlane.o" \
  d1666472216986a2fd023c1e898b1f4c4a6152cf0f56e4db33183ca540e51ddf "$old/nexus-s25-q4-rowlane-micro" \
  | sha256sum -c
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
  "-I$repo/titan_native/include" "-I$repo/titan_native" "-I$candidate"
)
"${CXX:-c++}" "${flags[@]}" -c "$here/confirm.cpp" -o "$out/confirm.o"
"${CXX:-c++}" -pthread "$out/confirm.o" "$old/rowlane.o" -Wl,--start-group "${archives[@]}" \
  -Wl,--end-group -o "$out/nexus-s25-q4-rowlane-confirm"
sha256sum "$out/nexus-s25-q4-rowlane-confirm"
