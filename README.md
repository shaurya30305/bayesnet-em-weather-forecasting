# Bayesian Network Parameter Learning with EM

Learns the **conditional probability tables (CPTs)** of a Bayesian network from **incomplete data** using the **Expectation–Maximization (EM)** algorithm, then supports probabilistic inference over the completed network.

The target domain is **severe-weather / hail forecasting**: the `HailFinder` Bayesian network (~56 variables spanning upper-air conditions, storm-development factors, radar/satellite observations, and outcomes like `HAIL`, `HAIL_SIZE`, `SEVERE_STORM`, `TORNADO`). Real meteorological records contain missing measurements (sensor failures, unreported variables), so some or all CPT entries are unknown and must be estimated from data.

## What it does

1. **Parse** a network in `.bif` (Bayesian Interchange Format), where unknown probabilities are flagged as `-1`.
2. **Learn** the missing CPT entries from a dataset of historical records, some with missing fields, via EM:
   - **E-step:** compute expected sufficient statistics (soft counts) for incomplete records given the current parameters.
   - **M-step:** re-estimate each CPT from those expected counts; iterate to convergence.
3. **Infer** posterior quantities over the learned network, e.g. `P(HAIL = True | evidence)`.

## Implementation

`em.py` is a self-contained implementation. It includes:

- A `GraphNode` representation carrying each variable's domain, parents/children, and CPT, with precomputed parent-index radices/multipliers for fast CPT addressing.
- A `.bif` parser building the directed graph and the (partially specified) CPTs.
- The EM loop over fully- and partially-observed records, producing maximum-likelihood CPT estimates.

## Usage

```bash
python3 em.py <network.bif> <data.dat>
```

The input network supplies structure (variables + parents) with `-1` placeholders for unknown probabilities; the data file lists records with features in the same order as the network (missing values marked accordingly). Output is the network with learned CPTs.

See `docs/assignment.pdf` for the full specification, the `.bif` grammar, and the data format.
