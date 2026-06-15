"""parameter-golf: a sweep-and-select harness for small-LM training competitions.

Public surface:

- ``pgolf.backends``   pluggable compute backends (SSH rig, SLURM cluster).
- ``pgolf.sweep``      run candidates and watch long runs for divergence.
- ``pgolf.select``     filter, rank, and significance-test sweep results.
- ``pgolf.tokenizer``  build a BPE tokenizer and its byte-length LUTs.
"""

__version__ = "0.1.0"
