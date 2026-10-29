"""Convert S-MARQUES (Marques & Freitas strips, UFES release, D1) into the strip contract.

    python -m strip.datasets.s_marques data/external/ufes_paixao/raw data/s_marques

See _ufes.py for the source layout, ground-truth encoding and conversion choices.
"""

from ._ufes import main

if __name__ == "__main__":
    main("s_marques")
