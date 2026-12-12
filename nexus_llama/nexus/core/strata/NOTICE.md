# Strata checkpoint retention policy

Imported unchanged from [BlockYugaLabs/Strata](https://github.com/BlockYugaLabs/Strata/tree/a7d3bf7fcfc18d4b17de5fe9163bdd54b3dc3e95).
MIT; see LICENSE in this directory. Copyright (c) 2026 Niko1221 and the Strata contributors.

- program/conv_cache.hpp ← include/strata/program/conv_cache.hpp
  SHA256 83717540db5efafd7d84e809e5f19638a4548aa07671400bdecb483d3279810a
- conv_cache_test.cpp ← src/program/conv_cache_test.cpp
  SHA256 a97118999adf7d058fdc94f24a973eb7413482516d0aaf4a13918af853374e4a

Only the portable checkpoint eviction policy and its CPU test are used. Nexus
owns the llama sequence snapshots, byte admission, branch filtering, exact
answers and restoration. No raw Strata state, GPU kernel, projection vector,
weights, font or third-party subdirectory is used. This is not a port or
performance reproduction of Strata's GPU runtime.
