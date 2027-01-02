#!/bin/sh
# Checks the proofs. Needs Lean 4.36.0-rc1 and a built Mathlib: MATHLIB_PACKAGES is a `.lake/packages` folder. It is only read.
set -eu
cd "$(dirname "$0")"
path=""
for p in "${MATHLIB_PACKAGES:?set it to a .lake/packages folder with a built mathlib}"/*; do path="$path:$p/.lake/build/lib/lean"; done
LEAN_PATH="${path#:}" exec lean +leanprover/lean4:v4.36.0-rc1 BitWalkFoundations.lean
