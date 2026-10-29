"""Learned edge compatibility for vertically strip-shredded pages.

Modules:
  pages     page sources: PDF pages rendered at 300 dpi, and Serbian text re-set
            in new layouts (Cyrillic and Latin) from the PDFs' text layers
  shred     virtual shredder: vertical strips of random width with frayed cuts,
            ink loss, bowing, skew, blur, noise and JPEG, laid on the blue backing
  bands     edge bands of extracted pieces (pieces.extract, same as inference),
            cached per shredded page
  model     EdgeNet (asymmetric per-position metric, after Paixão et al. CVPR 2020)
            and PairNet (pretrained timm backbone on two-sided edge crops)
  train     self-supervised training and calibration on held-out synthetic pages
  compat    CLI: calibrated log-odds matrix for a dataset
  bench     standalone and single-page evaluation on a dataset with ground truth
"""
