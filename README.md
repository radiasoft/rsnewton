# rsnewton
Simulation tools to support design and control studies for high intensity superconducting linacs

# Installation
`pip install -e .`

# Lattice trimming utility 
Creates a new opal sim with the initial bunch distribution computed at the start element

`rsnewton lattice trim-lattice template.i CAV060 D234 --output-dir CAV060_to_end --opal-bin opal --mpi-ranks 16`

- template.i — the full lattice file
- CAV060 — start element (trim precomputes the real tracked beam up to here)
- D234 — end element (last placed element in BL1's LINE=(...))
- --output-dir — optional, defaults to CAV060_to_end next to the input if omitted
- --opal-bin/--mpi-ranks — optional; use --mpi-ranks to run the precompute step under mpirun -np 16 instead of serial opal

# Failure studies
`studies/failures/` fails one element (RF cavity or solenoid) and re-tunes its
neighbors with PyBOBYQA. Run from a study directory holding `template.i`,
`nominal.stat` and the field maps:

`python studies/failures/optimize_all.py --element CAV --screen --hosts 6`

`python studies/failures/optimize_all.py --element CAV --hosts 6 --min-penalty 0`

- --element CAV|SOL — element type to fail
- --screen — run each uncorrected failure and write screening_<TYPE>.csv (needed before optimizing)
- --hosts — rsmpi cluster hosts (default launcher); use --launcher mpirun --jobs N --ranks M to run locally
- --only / --lower / --upper — rerun chosen failures with other knob limits

`studies/failures/plot_solenoid_failures.ipynb` plots the solenoid results.
