#!/bin/bash
# Regenerate the figures and tables of the Neurocomputing version from the result files in results/:
# main-text Figs. 1-5 (nc_fig1_diversity.py ... nc_fig5_bandwidth.py), main Tables 1-3 (nc_tables.py), and the
# tables of the supplementary material (nc_supp_tables.py, which runs nc_supp_tables_f1.py ... f11.py; they cover
# E30-E39).
#   bash code/figures/make_all_nc.sh
# Run from any directory. Vector PDFs go to build/fig/ (plus 600-dpi PNG previews in build/png/), LaTeX tables to
# build/tables/ at the repository root (SNN29_ROOT overrides the root; NC_PNG=<dir> moves the PNG previews).
# The interpreter is taken from $PY (default python3). Needs numpy, pandas, and matplotlib.
# Result files stored as <name>.csv.gz are unpacked next to the archive (gunzip -k) first.
# The tables of the earlier builds are made by make_all.sh (locked protocol) and make_all_revised.sh (E15-E29).
# The number maps between the earlier and the new supplement (nc_supp_map.py) need the .aux file of a compiled
# supplement and are therefore not part of this build; run
#   python code/figures/nc_supp_tables.py --new-aux <supplement.aux>
# to build them together with the tables.
set -e
PY=${PY:-python3}
cd "$(dirname "$0")/../.."
for z in results/*.csv.gz results/*/*.csv.gz; do
  [ -f "$z" ] && [ ! -f "${z%.gz}" ] && gunzip -k "$z"
done
cd code/figures
for s in nc_fig1_diversity nc_fig2_ste nc_fig3_mechanism nc_fig4_calib nc_fig5_bandwidth nc_tables nc_supp_tables; do
  echo "== $s"
  $PY $s.py
done
echo "figures and tables written to build/fig and build/tables"
