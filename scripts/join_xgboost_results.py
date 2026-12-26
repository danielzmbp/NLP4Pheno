"""Join the per-relation XGBoost pickles into one binary.pkl.

Each input is written by scripts/xgboost_binary_snakemake_cpu.py as a list of
``[phenotype, accuracy, booster]`` entries for one relation. The combined file
is a dict keyed by relation name, which is what
scripts/create_evolution_dataset_snakemake.py reads.
"""

import pickle
from pathlib import Path

results = {}
for item in sorted(str(path) for path in snakemake.input):  # noqa: F821
    relation = Path(item).stem
    with open(item, "rb") as handle:
        results[relation] = pickle.load(handle)
    print(f"{relation}: {len(results[relation])} models", flush=True)

output = Path(snakemake.output[0])  # noqa: F821
output.parent.mkdir(parents=True, exist_ok=True)
temporary = output.with_suffix(output.suffix + ".tmp")
with open(temporary, "wb") as handle:
    pickle.dump(results, handle)
temporary.replace(output)
print(f"Wrote {len(results)} relations to {output}", flush=True)
