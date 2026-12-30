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

## Numerical verification

The implementation includes a NumPy planar-cross-product compatibility correction and five data-free tests for mechanics invariants (area, stiffness, contact, division and a one-step simulation). Run `MPLBACKEND=Agg python -m unittest -v` (or `python -m unittest -v` on a desktop). The actual toy entry point was also run to generate a wound-closure figure in a temporary test environment. These tests establish numerical smoke behavior, not biological calibration. Future work: compare against reference single-cell benchmark data, report parameter sensitivity and validate under independent controlled experiments.
