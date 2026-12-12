# LPPR-DAG

Full Bayesian data analysis of gene expression in terms of gene-expression
programmes (GEPs), with a directed acyclic graph that makes the causal
assumptions explicit.

Models baseline programmes from control cells, novel programmes from
perturbed cells, and the effects of perturbation, donor and cell type, with
Reactome (Open Targets) and GO annotations as structured priors.

Rust core (density/gradient, NUTS via nuts-rs) with Python bindings.
Reuses the data already prepared for the LPPR proof of concept.

Design: `docs/dag.md`.
