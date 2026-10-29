"""Convert S-ISRI-OCR (UFES, D2) into the strip contract.

    python -m strip.datasets.s_isri_ocr data/external/ufes_paixao/raw data/s_isri_ocr

See _ufes.py for the source layout, ground-truth encoding and conversion choices.
"""

from ._ufes import main

if __name__ == "__main__":
    main("s_isri_ocr")
