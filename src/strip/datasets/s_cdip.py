"""Convert S-CDIP (UFES, D3: 100 RVL-CDIP pages, real mechanical shredding) into the strip contract.

    python -m strip.datasets.s_cdip data/external/ufes_paixao/raw data/s_cdip

See _ufes.py for the source layout, ground-truth encoding and conversion choices.
"""

from ._ufes import main

if __name__ == "__main__":
    main("s_cdip")
