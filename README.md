# cell_FEM

`dycelfem.py` is a runnable baseline implementation of Dynamic Cellular FEM
(DyCelFEM) for 2-D migration, growth, contact, and proliferation.  It represents
each cell by an oriented polygon filled with constant-strain triangular finite
elements, assembles a plane-stress stiffness matrix, and solves the nodal
displacement system at every time step.

```bash
pip install -r requirements.txt
python dycelfem.py
```

The command generates `dycelfem_wound_closure.png`, a toy wound-closure scene
showing cell boundaries and their finite-element meshes.  The implementation is
a compact teaching/research baseline informed by [PMC5414907](https://pmc.ncbi.nlm.nih.gov/articles/PMC5414907/), not a calibrated biological model.

## Numerical checks

Run `MPLBACKEND=Agg python -m unittest -v` (or just `python -m unittest -v` on a desktop). Checks cover polygon area, stiffness symmetry and rigid translations, area conservation on division, equal-and-opposite contact forces, and a finite one-step wound closure simulation. These numerical invariants are not validation of a biological model.
