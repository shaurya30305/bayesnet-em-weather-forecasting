# Bayesian Network Parameter Learning with EM

Learns the **conditional probability tables (CPTs)** of a Bayesian network from **incomplete data** using the **Expectation–Maximization (EM)** algorithm, then supports probabilistic inference over the completed network.

## Problem

Given a Bayesian network's **structure** (variables, their domains, and parent relationships) but with **some or all conditional probabilities unknown**, estimate those probabilities from a dataset of historical records — where individual records may have **missing values** (sensor failures, unreported variables). Once learned, the network answers inference queries such as `P(HAIL = True | evidence)`.

The motivating domain is **severe-weather / hail forecasting** with the `HailFinder` network (~56 variables spanning upper-air conditions, storm-development factors, radar/satellite observations, and outcomes like `HAIL`, `HAIL_SIZE`, `SEVERE_STORM`, `TORNADO`).

### Network format (`.bif`)
Standard Bayesian Interchange Format. Unknown probabilities are flagged with `-1` and must be learned:
```
variable A { type discrete[2] { "true" "false" }; }
...
probability ( A ) { table -1 -1 ; };
probability ( C | A B ) { table -1 -1 -1 -1 -1 -1 -1 -1 ; };
```

### Data format
CSV, one record per line, with values in the **same order** as variables appear in the network. A missing value is written as `?`:
```
true,true,true
?,true,false
true,?,true
```

## Method

`em.py` implements EM from scratch:

1. **Parse** the `.bif` network into a directed graph of `GraphNode`s, each holding its domain, parents/children, and CPT (with precomputed parent-index multipliers for fast CPT addressing).
2. **E-step:** for records with missing fields, compute the expected sufficient statistics (soft counts) over the unknown values given the current parameters.
3. **M-step:** re-estimate each CPT entry from the (fractional) counts; iterate until the parameters converge.
4. **Output** the completed network with all `-1` entries filled in.

```bash
python3 em.py <network.bif> <data.csv>     # writes solved_hailfinder.bif
```

## Testing

`run_tests.sh` generates a synthetic dataset from a **known** distribution (with ~12% of values randomly masked), runs EM to learn the network's unknown CPTs, and verifies that the learned parameters are valid distributions **and recover the planted ground truth**:

```bash
./run_tests.sh
```

Expected output:

```
1) Generating seeded dataset (400 records, ~12% values missing)
2) Running EM to learn unknown (-1) parameters
3) Validating learned network
  P(A=true) learned = 0.700  (planted 0.700)
  P(B=true) learned = 0.408  (planted 0.400)
  ALL CHECKS PASSED

TEST PASSED
```

The validator ([`tests/validate.py`](tests/validate.py)) confirms no `-1` parameters remain, every distribution sums to 1, all probabilities lie in `[0,1]`, and the recovered priors match the data-generating model within tolerance. Fixtures: the toy network [`tests/sample.bif`](tests/sample.bif) (`A → C ← B`) and the seeded generator [`tests/gen_data.py`](tests/gen_data.py).
