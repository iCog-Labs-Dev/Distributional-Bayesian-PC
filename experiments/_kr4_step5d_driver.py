import json
from experiments.kr4_benchmark import (
    run_twelve_cell_elbo_multiseed, run_n_sweep_elbo, run_ambiguous_benchmark_elbo, run_wald_on_elbo_twelve_cell
)

print("=== ELBO corrected: 12-cell, seeds 0-2 ===", flush=True)
r1 = run_twelve_cell_elbo_multiseed(seeds=(0,1,2), max_epochs=4000, downstream_noise_correction=True)
json.dump(r1, open('runs/benchmark/elbo_corrected_twelve_cell.json','w'), indent=2, default=str)

print("=== ELBO corrected: N-sweep, seeds 0-2 ===", flush=True)
r2 = run_n_sweep_elbo(seeds=(0,1,2), downstream_noise_correction=True)
json.dump(r2, open('runs/benchmark/elbo_corrected_n_sweep.json','w'), indent=2, default=str)

print("=== ELBO corrected: ambiguous benchmark, seeds 0-2 ===", flush=True)
r3 = run_ambiguous_benchmark_elbo(seeds=(0,1,2), downstream_noise_correction=True)
json.dump(r3, open('runs/benchmark/elbo_corrected_ambiguous.json','w'), indent=2, default=str)

print("=== ELBO+W: 12-cell, seeds 0-2 ===", flush=True)
r4 = run_wald_on_elbo_twelve_cell(seeds=(0,1,2), max_epochs=4000)
json.dump(r4, open('runs/benchmark/elbo_wald_twelve_cell.json','w'), indent=2, default=str)

print("ALL STEP 5(d) ELBO RUNS DONE", flush=True)
