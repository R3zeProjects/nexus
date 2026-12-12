"""Compatibility entrypoint. This command never invokes git or publishes results."""

from nexus_simple.verify_rewrite import main

if __name__ == "__main__":
    raise SystemExit(main())
