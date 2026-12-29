ebsdsim documentation
=====================

**Dynamical EBSD master-pattern simulation for Python.**

``ebsdsim`` computes EBSD master patterns from a crystal structure, with dynamical diffraction, on
the GPU. The transport equation gives the backscattered electrons (how many, with how much energy,
from which depth), from each atom's own potential. A diffraction solver gives the intensity that leaves
the crystal in every direction. The output is raw intensities; display scaling is applied on demand.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   quickstart
   parameters
   library
   api

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
