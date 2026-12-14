"""Regenerate every Cubism figure. Computes catalogue results first if they are missing."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
needed = ["catalogue_organisation.csv", "catalogue_cubical.csv",
          "catalogue_topology_factorisation.csv", "pairwise_null.csv"]
if "--recompute" in sys.argv or not all((RESULTS / f).exists() for f in needed):
    subprocess.run([sys.executable, "compute_catalogue.py"], cwd=HERE, check=True)

FIGURES = [
    "fig_framework_chain", "figS_q5_anatomy", "fig_configurational_weighted_shape",
    "fig_recursive_architecture", "fig_cubical_anatomy", "fig_real_supports",
    "fig_classification_topology", "fig_organisation_vs_null", "fig_gallery",
]
for f in FIGURES:
    subprocess.run([sys.executable, f"{f}.py"], cwd=HERE, check=True)
print("all figures written to out/")
