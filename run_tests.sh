#!/usr/bin/env bash
# Generates a synthetic dataset from a known distribution (with missing
# values), runs EM to learn the network's unknown CPTs, and verifies that
# the learned parameters are valid and match the planted ground truth.
set -u
cd "$(dirname "$0")"

echo "1) Generating seeded dataset (400 records, ~12% values missing)"
python3 tests/gen_data.py || exit 1
echo "2) Running EM to learn unknown (-1) parameters"
python3 em.py tests/sample.bif tests/sample.dat || { echo "EM failed"; exit 1; }
echo "3) Validating learned network"
if python3 tests/validate.py; then echo; echo "TEST PASSED"; exit 0
else echo; echo "TEST FAILED"; exit 1; fi
