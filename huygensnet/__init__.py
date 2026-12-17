"""HuygensNet: seismic phase picking with learnable causal Huygens–Fresnel propagation kernels.

Main entry points
-----------------
- ``huygensnet.picking_coarse_to_fine.build_c2f_picker``: coarse-to-fine picker (wave-field proposal + bounded CNN refinement)
- ``huygensnet.picking_model.STEADHNFPickingModel``: compact single-rate picker used by the coda-facies study
- ``huygensnet.kernel.HuygensKernel``: the learnable causal propagation kernel
"""

__version__ = "1.0.0"
