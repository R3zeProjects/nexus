"""Derive the independent Qwen4 mark table from exact stock v0.7.4 Unicode flags."""

import hashlib
import re
import sys
from itertools import pairwise
from pathlib import Path

SHA256 = "83e7563f59fd92b6a08e09bff60dca3a4909e291a23ad88e06e867990c04e7ee"


def derive(source):
    raw = Path(source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("use exact v0.7.4 src/unicode-data.cpp")
    table = re.search(r"\bunicode_ranges_flags\s*=\s*\{(.*?)\};", raw.decode(), re.DOTALL)[1]
    flags = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{(0x[\dA-Fa-f]+),\s*(0x[\dA-Fa-f]+)\}", table)]
    if not flags or flags[0][0] != 0 or flags[-1][0] != 0x110000:
        raise ValueError("unexpected source range")
    marked = []
    for (first, flag), (pivot, _) in pairwise(flags):
        if first >= pivot:
            raise ValueError("unordered source range")
        if flag & 16:
            if marked and marked[-1][1] + 1 == first:
                first = marked.pop()[0]
            marked.append((first, pivot - 1))
    if len(marked) != 310 or sum(last - first + 1 for first, last in marked) != 2450:
        raise ValueError("unexpected Qwen4 Mark table")
    return marked


def main():
    ranges = derive(sys.argv[1])
    print("// Modified Unicode 15.1.0 data, © 2023 Unicode, Inc. See UNICODE-LICENSE.txt.")
    print("// Derived by tools/qwen4_marks.py from exact v0.7.4; do not edit.")
    print("#pragma once\nnamespace titan::qwen4::v1::detail {")
    print("struct MarkRange final { char32_t first,last; };")
    print("inline constexpr MarkRange marks[]{")
    for first, last in ranges:
        print(f"    {{0x{first:x},0x{last:x}}},")
    print("};\n} // namespace titan::qwen4::v1::detail")


if __name__ == "__main__":
    main()
