# Literature survey: reassembling strip-shredded documents (to October 2026)

Aim: reach at least 95% neighbour accuracy on vertical 4–6 mm strip-shredded text pages
(Serbian Cyrillic and Latin), checked independently, and scale to about 1,000 pages
(about 50,000 strips).

Conventions:
- Every claim links to a source.
- **[unverified]** marks claims I could not check against a primary source. Where I could
  read only a secondary page or abstract, I say so.
- "D1/D2/D3" are the benchmarks under `data/`: S-MARQUES (60 pages, 1,370 strips),
  S-ISRI-OCR (20 pages, 505 strips) and S-CDIP (100 pages, 2,292 strips). Our manifests
  hold exactly those counts, and they match the papers.

---

## 0. Summary of the ten most important findings

1. **The best published numbers on D1 and D2 come from one group (Paixão et al., UFES)
   and one recipe.** A self-supervised CNN scores how well two strips fit, using small
   32×32 windows sampled along the cut. Training uses simulated shredding of clean
   documents. The scores go to Concorde, which solves the resulting ATSP exactly.
   - Best single-page means: D1 96.78 ± 4.44 and D2 95.39 ± 6.02 (two different models).
   - Best multi-page results: D1 97.08% (all 60 pages mixed) and D2 97.22% (all 20 pages
     mixed).
   - Sources: [CVPR 2020, Table 1 and §5.2](https://arxiv.org/abs/2003.10063);
     [PR 2020](https://arxiv.org/abs/2007.00779).
   - Nobody has published a clearly better number on D1, D2 or D3 since 2020. The only
     new 2026 result on D2 uses a different metric (94.8%,
     [Wu et al., IJRA 2026](https://ijra.iaescore.com/index.php/IJRA/article/download/21113/13265)).
2. **The literature metric is lenient, and it is not our `neighbor_accuracy`.**
   - Multi-page accuracy counts "last strip of any page → first strip of any other page"
     as correct ([PR 2020 §4.3, Eq. 2](https://arxiv.org/abs/2007.00779)).
   - It divides by n−1 adjacencies of one concatenated sequence.
   - Single-page numbers are per-page means with large spread (sd 4–23 pp).
   - Our `literature_accuracy` in `src/strip/evaluate.py` reproduces this metric. Any claim
     of "beating the state of the art" must use it, and should report strict
     `neighbor_accuracy` alongside.
3. **The scorer matters more than the solver, but the solver is not free.** In PR 2020 the
   same deep scorer with greedy nearest-neighbour assembly ("Proposed-NN") loses accuracy
   as pages are mixed. With Concorde the accuracy stays flat
   ([PR 2020 §5.3, Fig. 14](https://arxiv.org/abs/2007.00779)).
   - Our greedy path cover is therefore a known weakness.
   - Our 46% on D2 against their 95–97% is mostly a scorer gap: hand-crafted pixel features
     against a learned scorer. Marques & Freitas pixel/colour features score 8.05% on D2
     under the same protocol ([CVPR 2020 Table 1](https://arxiv.org/abs/2003.10063)).
4. **A pairwise CNN does not scale to 50,000 strips. Embedding the two edges separately
   does.**
   - DeepRec-CL (SIBGRAPI 2018 / PR 2020) runs one network pass per ordered pair. It needed
     more than 80 minutes for the 505 strips of D2.
   - The CVPR 2020 metric-learning model embeds each strip's left and right edge once, then
     compares them by distance: 3.73 minutes, about 22× faster, with similar accuracy
     ([CVPR 2020 §5](https://arxiv.org/abs/2003.10063);
     [CTD 2023 Fig. 8](https://sol.sbc.org.br/index.php/ctd/article/download/24845/24666)).
   - At 50,000 strips, only "embed once, then search nearest neighbours / block" is
     feasible. A pairwise CNN would need roughly 10⁴ times the D2 time
     (my extrapolation, not a published number).
5. **Exact Concorde does not scale to 50,000 strips; LKH-3 does.**
   - Concorde's largest solved symmetric instance has 85,900 cities, and that took a
     dedicated multi-year computation ([Concorde](https://www.math.uwaterloo.ca/tsp/concorde.html),
     [pla85900](https://math.uwaterloo.ca/tsp/pla85900/index.html)).
   - Our ATSP with unknown strip orientation becomes a 100,000-node asymmetric GTSP, about
     200,000 nodes after the symmetric transform. LKH handles the GTSP through an ATSP
     transformation, tested up to 17,180 clusters
     ([Helsgaun 2015, MPC](https://opus4.kobv.de/opus4-mpc/frontdoor/index/index/year/2024/docId/87)).
   - At 50,000 strips we should first split the pile by page or document, then run LKH-3
     per block on a sparse top-k candidate graph.
6. **No learned global "permutation solver" has been shown beyond about 1,000 pieces.**
   - Gumbel-Sinkhorn was tested up to 6×6 = 36 pieces ([Mena et al. 2018](https://arxiv.org/abs/1802.08665)).
   - Positional Diffusion and DiffAssemble were tested up to about 30×30 = 900 pieces
     ([DiffAssemble slides](https://cvpr.thecvf.com/media/cvpr-2024/Slides/30390.pdf)).
   - 3D fracture methods (Jigsaw, PuzzleFusion++) work on objects with tens of fragments.
   - Classical greedy and genetic solvers handle 9,600–30,745 pieces
     ([Gallagher 2012](https://mlanthology.org/cvpr/2012/gallagher2012cvpr-jigsaw),
     [Sholomon et al.](https://arxiv.org/abs/1711.06769)).
   - These learned methods are useful at most as local refiners, not as the global solver.
7. **Language and OCR evidence is under-explored and fragile in the literature.**
   - Liang & Li's OCR "word-path" metric scored above 70% on two real instances of up to
     39 strips, and 41.8% on a 56-strip instance. It was about 16× slower than the deep
     scorer ([PR 2020 §2](https://arxiv.org/abs/2007.00779);
     [Liang & Li, TMM](https://repository.lsu.edu/eecs_pubs/691)).
   - Under the PR 2020 protocol it fell below 50% on D1 ([PR 2020 §5.3](https://arxiv.org/abs/2007.00779)).
   - Nobody has published an LM pointwise-mutual-information re-scorer on top of a strong
     visual scorer. This is an open gap and our most original lever. It has to be used as a
     second stage on ambiguous candidates, not as the primary scorer.
8. **Multimodal LLMs are poor reassemblers today.**
   - On ShredBench (ACL 2026 Findings), the best model, Gemini 3 Pro, reaches only NED 0.41
     on 16-fragment pages. Scores collapse when the text is replaced by nonsense words,
     which shows the models lean on language priors rather than on edge evidence
     ([ShredBench](https://arxiv.org/html/2604.23813v2)).
   - On Jigsaw-Puzzles, Gemini-2.5-Pro reaches 30% on order restoration
     ([Lyu et al. 2025](https://arxiv.org/abs/2505.20728)).
   - VLMs may serve only as a tie-break verifier on a handful of candidates, run locally
     for privacy. They should not be a solver.
9. **Human-in-the-loop review is the proven route to the last few points, and it is the
   right fit for accountability work.**
   - Paixão et al.'s recommender flags likely-wrong joins for review. Reviewing 25% of
     joins on D3 corrected 87 of 220 errors: +3.80 pp, about 40% fewer errors
     ([PRL 2022](https://aminer.org/pub/634da4a990e50fcafd84a187/a-human-in-the-loop-recommendation-based-framework-for-reconstruction-of-mechanically);
     [CTD 2023 §5](https://sol.sbc.org.br/index.php/ctd/article/download/24845/24666)).
   - From those numbers I derive a baseline of about 90.4% for the 100 mixed D3 pages
     (1 − 220/2,291).
   - Every real-world success (the DARPA Shredder Challenge winner, Stasi manual
     reconstruction) combined algorithms with human verification
     ([Route Fifty](https://www.route-fifty.com/cybersecurity/2011/12/winning-the-darpa-challenge-crowdsourcing-algorithms-and-detective-work/283328/);
     [Bundesarchiv](https://www.bundesarchiv.de/stasi-unterlagen-archiv/rekonstruktion/)).
10. **Domain shift is the main risk for Serbian documents.**
    - The published models were trained on English (ISRI, CDIP) and evaluated
      cross-dataset on Portuguese (D1).
    - The only non-Latin-script result is Simplified Chinese at 86.5% against 94.8% for
      Western text, from the same pipeline ([Wu et al. 2026](https://ijra.iaescore.com/index.php/IJRA/article/download/21113/13265)).
    - Cyrillic has many vertically symmetric glyph parts (п/н/и/ш), so synthetic training
      on rendered Serbian documents in the fonts actually used by Serbian administration is
      a must.
    - No published work covers Cyrillic strip shredding (none found).

---

## 1. Shredded-document reconstruction

### 1.1 Early and combinatorial work (2008–2013)

| Work | Method | Data | Reported result | Code |
|---|---|---|---|---|
| Prandtstetter & Raidl, HM 2008, "Combining forces to reconstruct strip shredded text documents" ([pdf](https://www.ac.tuwien.ac.at/files/pub/prandtstetter-08b.pdf)) | Strip ordering as a combinatorial problem; VNS plus a human-in-the-loop GUI | Simulated strips | Beats an earlier algorithm; numbers not extracted **[unverified]** | none found |
| Morandell, MSc TU Wien 2008 ([pdf](https://www.ac.tuwien.ac.at/files/pub/morandell_08.pdf)) | Text-line misalignment cost, binary images | 60 simulated instances | "Reconstructed more than half" of the instances (abstract, via search result) | none |
| Prandtstetter & Raidl 2009, cross-cut ([pdf](https://www.ac.tuwien.ac.at/files/pub/prandtstetter-09b.pdf)) | VNS and ant colony optimisation for cross-cut; NP-hardness argument | Simulated | Qualitative | none |
| Schauer, Prandtstetter & Raidl, HM 2010 ([pdf](https://www.ac.tuwien.ac.at/files/pub/schauer_10.pdf), [dblp](https://dblp.org/rec/conf/hm/SchauerPR10)) | Memetic algorithm (genetic algorithm plus restricted VNS) for cross-cut | Simulated cross-cut | "Clearly outperforms" ACO and VNS | none |
| Marques & Freitas, SAC 2009 ([doi](https://doi.org/10.1145/1529282.1529475)); journal version IEEE LatAm 2013 | Colour (RGB/HSV) edge features plus greedy nearest neighbour; created the strips that became D1 | Own 200 documents | 97.68% RGB and 98.53% HSV on their own data (secondary summary; [link](https://manuscript.isc.ac/Inventory/49/59314.htm)) **[unverified metric]** | none |
| Perl, Diem, Kleber & Sablatnig, ICDP 2011 ([dblp](https://dblp.org/rec/conf/icdp/PerlDKS11)) | OCR of partial characters at strip borders using local features; no binarisation | Small real set | Numbers not available **[unverified]** | none |
| Richter, Ries, Cebron & Lienhart, IEEE TMM 2013, "Learning to reassemble shredded documents" ([postprint](https://opus.bibliothek.uni-augsburg.de/opus4/files/61042/61042.pdf)) | SVM over shape and content local features finds corresponding points; document graph | 120 magazine pages, hand-shredded and annotated | First quantitative evaluation of assembly (per the authors) | none |

Note the gap between Marques & Freitas' own 97–98% and their 8.05% (D2) and 29.18% (D1)
under Paixão's protocol ([CVPR 2020 Table 1](https://arxiv.org/abs/2003.10063)). Numbers
reported on simulated or self-made data do not transfer, and only shared real shredded
benchmarks count.

### 1.2 DARPA Shredder Challenge 2011
- Five puzzles of hand-fed cross-cut shreds. The winning team, "All Your Shreds Are
  Belong To U.S." (Otávio Good and colleagues), solved all five.
- Their custom computer-vision code proposed fragment pairings, and humans verified them.
  Cues were tear shape, ink marks, line connections and colour. The team spent about 600
  person-hours and tuned the code per puzzle
  ([Route Fifty](https://www.route-fifty.com/cybersecurity/2011/12/winning-the-darpa-challenge-crowdsourcing-algorithms-and-detective-work/283328/);
  [ABC](https://abcnews.go.com/blogs/technology/2011/12/calif-programmers-win-50k-in-pentagons-un-shredding-contest);
  [VAST'12 Deshredder paper](https://people.cs.vt.edu/naren/papers/vast12-deshredder.pdf)).
- No technical paper by the winners was found **[unverified internals]**.
- Lesson: score-driven iteration plus human verification.

### 1.3 Stasi records and the Fraunhofer IPK ePuzzler
- The Stasi material is about 600 million **hand-torn** fragments, not strip-shredded.
- Fraunhofer IPK's ePuzzler reconstructed only 23 bags, about 91,000 pages
  ([The Local/AFP 2019](https://www.thelocal.de/20191105/german-puzzlers-reconstruct-stasi-files-from-millions-of-fragments)).
  The Federal Court of Auditors called the roughly €17M effort a failure.
- Per the Bundesarchiv, scanning stopped in 2014 and puzzling in 2016
  ([Bundesarchiv](https://www.bundesarchiv.de/stasi-unterlagen-archiv/rekonstruktion/)).
- A June 2023 expression-of-interest procedure found no bidder with a proven method
  ([hib 582/2026](https://www.bundestag.de/presse/hib/kurzmeldungen-1194914)), and a new
  market survey is being prepared
  ([Bundesarchiv news](https://www.bundesarchiv.de/nachricht/neuer-anlauf-fuer-virtuelle-rekonstruktion-zerrissener/)).
- Manual reconstruction: about 1.7 million pages from more than 600 bags.
- Lesson for us: large-scale reconstruction failed on the data-capture and logistics side,
  not only on matching. Bag and pile locality is valuable side information.

### 1.4 The Paixão et al. line (UFES, Brazil), the current state of the art

| Paper | Compatibility model | Solver | Training data | Test protocol | Code |
|---|---|---|---|---|---|
| **TIFS 2018**, "Exploring character shapes for unsupervised reconstruction of strip-shredded text documents" ([IEEE](https://ieeexplore.ieee.org/document/8565900)) | Character-shape matching across the cut, unsupervised; fixed-size alphabet | Concorde (exact ATSP→TSP) | none | D1, D2 single-page | [docrec-tifs18](https://github.com/thiagopx/docrec-tifs18) (no license file) |
| **SIBGRAPI 2018**, "A deep learning-based compatibility score…" ([IEEE](https://ieeexplore.ieee.org/abstract/document/8614315)) ("Paixão-b", "DeepRec-CL") | CNN classifier on 32×32 windows straddling the joint (valid/invalid) | Concorde | Simulated shredding of ISRI-OCR documents | D2; abstract: "average accuracy of 94.58%" ([repo README](https://github.com/thiagopx/deeprec-sib18)) | [deeprec-sib18](https://github.com/thiagopx/deeprec-sib18) (no license file) |
| **CVPR 2020**, "Fast(er) reconstruction… deep asymmetric metric learning" ([CVF](https://openaccess.thecvf.com/content_CVPR_2020/html/Paixao_Faster_Reconstruction_of_Shredded_Text_Documents_via_Self-Supervised_Deep_Asymmetric_CVPR_2020_paper.html), [arXiv](https://arxiv.org/abs/2003.10063)) ("DeepRec-ML") | Two separate networks (first SqueezeNet blocks + projection, d=128) embed the right edge of one strip and the left edge of another; contrastive loss; compatibility is the distance; ±3 px vertical shift | Concorde | 100 CDIP documents, each cut virtually into 30 strips, 32×32 samples, Sauvola binarisation | D1, D2 single-page and multi-page | [deeprec-cvpr20](https://github.com/thiagopx/deeprec-cvpr20) (no license file) |
| **Pattern Recognition 2020**, "Self-supervised deep reconstruction of mixed strip-shredded text documents" ([arXiv](https://arxiv.org/abs/2007.00779), [doi](https://doi.org/10.1016/j.patcog.2020.107535)) | DeepRec-CL extended: SqueezeNet 1.1, 32×32 windows, ρ_black ≥ 0.2, 3000×32 input at inference, ±10 px shift | Concorde; greedy-NN baseline also run | Cross-database: Isri-OCR (800 documents) → test D3; CDIP (100 documents) → test D1, D2 | Incremental k = 1…5, 10, 15… mixed pages; introduces D3 (S-CDIP, 100 documents, 2,292 strips) | [deeprec-pr20](https://github.com/thiagopx/deeprec-pr20) (no license file; datasets and results downloadable) |
| **PR Letters 2022**, human-in-the-loop recommender ([abstract](https://aminer.org/pub/634da4a990e50fcafd84a187/a-human-in-the-loop-recommendation-based-framework-for-reconstruction-of-mechanically), [code](https://github.com/thiagopx/deeprec-prl22)) | DeepRec-CL or ML cost matrix; recommender picks joins for human review (OPT-R, OPT-RL, UNC-R, UNC-RL) | Concorde, re-solved with the human constraints | as above | D3 multi-page; 25% workload gives +3.80 pp (87 of 220 errors fixed) | yes (no license file) |
| PhD thesis 2022 ([UFES](https://dspace5.ufes.br/handle/10/15982)); CTD 2023 summary ([pdf](https://sol.sbc.org.br/index.php/ctd/article/download/24845/24666)); SIBGRAPI-Est 2023 ([pdf](https://sol.sbc.org.br/index.php/sibgrapi_estendido/article/download/27451/27263)) | Summary of the above. Scope: strip-cut only, correctly oriented strips. Cross-cut left as future work | | | | |

Code licensing: none of the `thiagopx` repositories declares a license (checked with
`gh api`, Oct 2026). Treat them as all-rights-reserved. Read them for method details, but
do not copy code without permission. Concorde is free for academic research only
([Concorde](https://www.math.uwaterloo.ca/tsp/concorde.html)).

Protocol details that matter for comparison:
- Strips are assumed upright. Orientation is **not** estimated in any Paixão paper
  ([CTD 2023](https://sol.sbc.org.br/index.php/ctd/article/download/24845/24666)). Our
  task, with unknown flips, is harder.
- D1 strips are nearly vertically aligned. D2 and D3 have more misalignment and edge damage
  ([PR 2020 §4.2](https://arxiv.org/abs/2007.00779)). Vertical shift search helps on
  D2/D3 and is irrelevant on D1 (Fig. 13).
- In the CVPR sensitivity study, d = 8 gave 94.57% (D1) and 97.27% (D2) single-page, the
  best of the d values tried ([CVPR 2020](https://arxiv.org/abs/2003.10063)). Reporting
  the best of a sweep on the test set is optimistic; Table 1's d = 128 numbers are the
  fair ones.
- Paired t-test from Table 2: on D2, ML vs CL is not significant (p = 0.522). On D1, CL
  beats ML (p = 0.007).

### 1.5 Other strip and cross-cut work, 2019–2026

| Work | Method | Data / result | Comparable to D1/D2/D3? |
|---|---|---|---|
| Liang & Li, IEEE TMM 2019/2020, "word-path metric + greedy composition optimal matching" ([LSU](https://repository.lsu.edu/eecs_pubs/691), [code](https://github.com/xmlyqing00/DocReassembly), no license) | Pixel + character + OCR word-level metric; TSP on a sparse graph; greedy composition with Kuhn–Munkres | Own DocDataset (60 synthetic puzzles of 20–60 strips) plus 3 real instances: >70% (≤39 strips), 41.8% (56 strips) ([via PR 2020 §2](https://arxiv.org/abs/2007.00779)); <50% mean on D1 in PR 2020 | Yes (in PR 2020 Fig. 14), and much worse |
| Alhaj, Sharieh & Sleit, ICTCS 2019 ([doi](https://doi.org/10.1109/ICTCS.2019.8923048)) | Colour strips, Hungarian algorithm | 96.2% on coloured documents (per [Wu 2026](https://ijra.iaescore.com/index.php/IJRA/article/download/21113/13265)) | No |
| Chen et al., ESWA 2019, cross-cut ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0957417419301538)) | Constrained seed k-means (row clustering) + ant colony | Simulated cross-cut (CUMCM-style) | No |
| ELM cross-cut, Soft Computing 2022 ([doi](https://doi.org/10.1007/s00500-022-07311-5)) | Extreme learning machine predicts the matching edge | Simulated, noisy | No |
| Madain, MTAP 2022, "Clustering paper shreds of different sizes" ([doi](https://doi.org/10.1007/s11042-022-13835-7)) | k-means on grey-level ranges, GLCM, Hu moments, SFTA, colour moments | Simulated strip-cut clustering accuracy about 85–93.5% (secondary summary) | Relevant to multi-document grouping |
| TEN (2022, [arXiv 2203.06488](https://arxiv.org/abs/2203.06488)), Edge2Vec (2022, [arXiv 2211.07771](https://arxiv.org/abs/2211.07771)) | Twin embedding networks for jigsaw pieces with eroded boundaries | Image jigsaws | Same "embed each edge" idea as DeepRec-ML; supports it |
| Wu, Chiang & Liu (Taiwan MoJ Investigation Bureau), IJRA 2026 ([pdf](https://ijra.iaescore.com/index.php/IJRA/article/download/21113/13265), CC BY-SA) | Re-implements DeepRec-CL (SqueezeNet 1.1, self-supervised) → ATSP → Concorde | D2 ("D2-mec"): **94.8%**; own Simplified-Chinese set (38–41 strips per page): 86.5% | **Different metric:** 1 − misplaced/total. Table 1 counts suggest a perfect page cannot reach 100%. Do not compare directly |
| Hyassat et al., JSCDM 2026 ([page](https://journal.uthm.edu.my/index.php/jscdm/article/view/23552)) | Edge dissimilarity, path TSP solved by cellular automata | Own 120 pages, 20/25/30 strips: 70.74% mean | No |
| Desai & Kannur?, SIVP 2025, "explainable AI… crosscut and hand-torn" ([doi](https://doi.org/10.1007/s11760-025-04807-z)) | Deep learning + graph optimisation + RL (abstract only) | **[unverified]**: paywalled; authors from a secondary listing | No |
| "Tree structured cooperative coevolutionary GA for fragment reconstruction", IEEE TEVC 2025 ([doi](https://doi.org/10.1109/TEVC.2025.3550742)) | Evolutionary | **[unverified]**: abstract not accessible | Unknown |
| PairingNet, ECCV 2024 ([arXiv 2312.08704](https://arxiv.org/abs/2312.08704), [code](https://github.com/zhourixin/PairingNet)) | GNN contour + texture features, contrastive global retrieval, pair matching | Torn image fragments; target in top-5 | Retrieval idea transfers |
| ShredBench, ACL 2026 Findings ([arXiv 2604.23813](https://arxiv.org/html/2604.23813v2), [code](https://github.com/ythere-y/ShredBench)) | Benchmark: MLLMs read Voronoi-shredded pages (8/12/16 pieces) and output the text | Best: Gemini 3 Pro, NED 0.33/0.37/0.41 | No; a negative result for MLLM-only reassembly |
| Guided collaborative reconstruction with a cobot, arXiv 2026 ([2607.03621](https://arxiv.org/html/2607.03621)) | SE2-LoFTR matching for torn fragments, human + robot | Torn documents | No |
| Survey: reassembling fractured objects, CGF 2024 ([arXiv 2410.14770](https://arxiv.org/abs/2410.14770)) | Survey | | Background |

Searches covering 2021–2026 found no new result on D1/D2/D3 under the Paixão protocol that
beats the 2020 numbers. Searches used: "strip shredded" plus deep learning; cross-cut;
Chinese 碎纸片 拼接 复原; Portuguese "reconstrução de documentos fragmentados"; and
Semantic Scholar citation lists of the CVPR 2020, SIBGRAPI 2018 and TIFS 2018 papers.
Semantic Scholar rate-limited the citation list for PR 2020, so that list is incomplete.
Most Chinese-language work is on the CUMCM-2013 simulated cross-cut problem, uses pixel
features, and does not report on these benchmarks.

---

## 2. General jigsaw and permutation learning: what transfers, and how far it scales

| Work | Key idea | Largest instance reported | Transfer to strips |
|---|---|---|---|
| Pomeranz, Shemesh & Ben-Shahar, CVPR 2011 ([pdf](https://www.cs.bgu.ac.il/~ben-shahar/Publications/2011-Pomeranz_Shemesh_and_Ben_Shahar-A_Fully_Automated_Greedy_Square_Jigsaw_Puzzle_Solver.pdf)) | Prediction-based compatibility; **best buddies** (mutually best neighbours); greedy placement | 3,300-piece datasets (BGU-3300) | Mutual-best pairs give confident seeds and a confidence score. Andaló et al. adapted the measure to documents: near 100% on simulated shredding, collapsing on real shredding ([PR 2020 §2](https://arxiv.org/abs/2007.00779)) |
| Gallagher, CVPR 2012 ([mlanthology](https://mlanthology.org/cvpr/2012/gallagher2012cvpr-jigsaw)) | **MGC** (Mahalanobis gradient compatibility); unknown orientation; tree-based greedy | 9,600 pieces solved perfectly (author's claim) | MGC is a strong hand-crafted baseline for edge continuity. Unknown orientation is our flip problem |
| Sholomon, David & Netanyahu, CVPR 2013 / later papers ([arXiv 1711.06769](https://arxiv.org/abs/1711.06769), [1711.06766](https://arxiv.org/abs/1711.06766)) | Genetic algorithm with a crossover that keeps good segments | 22,834 pieces; 30,745 in the journal version | Shows global search on 10⁴+ pieces is feasible with sparse good-buddy structure |
| Son, Hays & Cooper, ECCV 2014 ([pdf](https://faculty.cc.gatech.edu/~hays/papers/puzzle_eccv14.pdf)) | Loop constraints (small cycles of consistent matches) | Up to about 70% error reduction with unknown rotation | 1D strips have no loops. A **between-line** analogue is that every text line must agree on the same join |
| Paikin & Tal, CVPR 2015 ([CVF](https://openaccess.thecvf.com/content_cvpr_2015/html/Paikin_Solving_Multiple_Square_2015_CVPR_paper.html), [code](https://cgm.technion.ac.il/software-2dpuzzle/)) | Multiple puzzles mixed, missing pieces, unknown orientation; greedy from the most confident seed | Mixed puzzles of thousands of pieces | Directly our multi-page setting: seed from the most distinctive strips, grow pages, stop when confidence drops |
| Mena et al., ICLR 2018, Gumbel-Sinkhorn ([arXiv](https://arxiv.org/abs/1802.08665)) | Differentiable relaxation of permutations | ≤6×6 = 36 pieces; 21% misplaced at 5×5 on CelebA | **Does not scale** (n² doubly stochastic matrix, gradient through n×n). Useful only as a training loss for small local windows. We already use Sinkhorn balancing on scores, which is a different use |
| JigsawNet, Le & Li 2019 ([arXiv 1809.04137](https://arxiv.org/abs/1809.04137), [code](https://github.com/Lecanyu/JigsawNet)) | CNN verifies pairwise alignments; loop-based composition | Hundreds of irregular fragments | CNN verifier idea; same as DeepRec-CL |
| Positional Diffusion, 2023/PRL 2024 ([arXiv 2303.11120](https://arxiv.org/abs/2303.11120), [code](https://github.com/IIT-PAVIS/Positional_Diffusion)) | Diffusion over positions with an attention GNN; also sentence ordering | Small puzzles, up to about 12×12 **[unverified exact maximum]** | Full attention over the set is O(n²). Not at 50k |
| DiffAssemble, CVPR 2024 ([CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Scarpellini_DiffAssemble_A_Unified_Graph-Diffusion_Model_for_2D_and_3D_Reassembly_CVPR_2024_paper.html), [code](https://github.com/IIT-PAVIS/DiffAssemble)) | Graph diffusion with sparse attention (2.5× less memory) | 30×30 = 900 pieces; 11× faster than the fastest optimisation solver ([slides](https://cvpr.thecvf.com/media/cvpr-2024/Slides/30390.pdf)) | Usable per page (about 50 strips) as a refiner; **not** for the global problem |
| PuzzleFusion, NeurIPS 2023 ([arXiv 2211.13785](https://arxiv.org/abs/2211.13785)) | Diffusion for spatial puzzles (Voronoi jigsaws, room layouts) | Tens of pieces | Little transfer |
| Breaking Bad, NeurIPS 2022 D&B ([arXiv 2210.11463](https://arxiv.org/abs/2210.11463)); Jigsaw, NeurIPS 2023 ([arXiv 2305.17975](https://arxiv.org/abs/2305.17975)); PuzzleFusion++, ICLR 2025 ([arXiv 2406.00259](https://arxiv.org/abs/2406.00259)) | 3D fracture reassembly: fracture-surface segmentation and matching (Jigsaw); denoise-and-**verify** with a transformer verifier and agglomerative merging (PF++) | Objects with 2–20 fragments in the commonly used subset **[unverified]** | The **"propose then verify, merge agglomeratively"** pattern of PF++ transfers: merge strip chains when a verifier agrees |
| "Solving jigsaw puzzles with vision transformers", PAA 2025 ([doi](https://doi.org/10.1007/s10044-025-01484-z)) | ViT jigsaw | **[unverified]**: not read | — |

Bottom line for scaling:
- Every learned set-to-permutation model in this table was evaluated at ≤900 pieces.
- Large-scale solutions (≥10⁴ pieces) all combine a local pairwise score with best-buddy or
  greedy or genetic search, or with exact or heuristic TSP.

---

## 3. Global solvers

- **Formulation.** Strip ordering is a minimum-cost Hamiltonian path in a directed graph,
  which is an ATSP with a dummy node.
  - Paixão et al. turn the ATSP into a symmetric TSP with the Jonker–Volgenant
    transformation (2n nodes) and solve it exactly with Concorde + QSopt
    ([PR 2020 §3.2](https://arxiv.org/abs/2007.00779); Wu 2026 does the same).
  - With k mixed pages, one Hamiltonian path through all strips is used, and the metric
    forgives page boundaries.
- **Concorde.**
  - Exact; academic licence only ([Concorde](https://www.math.uwaterloo.ca/tsp/concorde.html)).
  - For the 2,292 strips of D3 (4,584 nodes after the transform) it worked in PR 2020.
  - It needs a dense matrix: 50k strips with orientation means 10⁵ nodes, so about 10¹⁰
    entries. Infeasible in memory as well as in time.
- **LKH / LKH-3** (Helsgaun).
  - Handles ATSP internally by a 2n symmetric transform.
  - Solves the equality GTSP (cluster-visit-once) via a GTSP→ATSP transformation, tested
    up to 17,180 clusters
    ([Helsgaun 2015](https://opus4.kobv.de/opus4-mpc/frontdoor/index/index/year/2024/docId/87),
    [tech report](https://ojs.ruc.dk/index.php/csrr/article/view/4697/2384)).
  - LKH-3 covers about 40 constrained TSP and VRP variants
    ([Zheng et al. on LKH-3](https://arxiv.org/pdf/2207.03876)).
  - The LKH-3 homepage (webhotel4.ruc.dk/~keld/research/LKH-3) was unreachable while I
    wrote this, so I could not verify the licence wording **[unverified]**. My
    understanding is that it is free for academic and non-commercial use.
  - Python wrappers exist, for example [elkai](https://libraries.io/pypi/elkai).
- **Unknown orientation as a GTSP.** Each strip has two views, upright and flipped 180°,
  which form a cluster. A tour visits exactly one view per cluster.
  - Join(a→b) in upright views equals join(b̄→ā) in flipped views, so the costs are
    consistent by construction.
  - This replaces our "orientation-gated greedy" with a principled global solve.
  - Alternative (cheaper): decide orientation per strip first (our classifier), then solve
    an ATSP, and repair with a flip-aware 2-opt.
- **Scaling recipe for 50k strips** (my synthesis, not a published result):
  1. Embed every strip's two edges; build a top-k (k ≈ 10–20) candidate graph with
     approximate nearest neighbours, O(n·k).
  2. Group strips into documents and pages by blocking features (see below) and by graph
     community detection on mutual-best joins.
  3. Run LKH-3 (A)GTSP per block of a few hundred to a few thousand strips with sparse
     candidates.
  4. Stitch the blocks and re-solve across block boundaries.
- **Multi-document clustering.**
  - Madain 2022 (grey-level ranges, k-means), above.
  - Ukovich et al. (MPEG-7 features) for strip grouping
    ([profile](https://nanolithography.spiedigitallibrary.org/profile/Anna.Ukovich-48874)).
  - Paikin & Tal's multi-puzzle seeding.
  - Strong physical blocking cues for our case: paper tint and whiteness, text-line pitch
    and baseline phase (same page, same line grid), font x-height, print density, and
    strip width (one shredder run). This is our design inference, not a published method.

---

## 4. Text, OCR and LM-based reassembly

- **Character-level matching across cuts.**
  - Paixão TIFS 2018 (character shapes, fixed alphabet; breaks down on mixed fonts and
    graphics: [PR 2020 §5.3](https://arxiv.org/abs/2007.00779)).
  - Perl et al. 2011 (OCR of partial characters).
  - Xing et al. (valid Chinese stroke combinations; cited in PR 2020).
  - The PR 2020 review: OCR "on corrupted characters is quite unstable", and methods that
    depend on segmenting text are fragile.
- **OCR word-level.** Liang & Li's word-path metric samples candidate sequences and OCRs
  whole words. Accuracy degrades with strip count and misalignment, and the method is
  slow (16× slower than DeepRec-CL at 60 strips)
  ([PR 2020 §2, §5.3](https://arxiv.org/abs/2007.00779)).
- **Language-model scoring.** No published strip-reconstruction paper uses a neural LM
  likelihood or PMI across the cut (none found).
  - ShredBench's case studies observe that contiguous tokens across a cut are the key
    success cue for MLLMs ([ShredBench](https://arxiv.org/html/2604.23813v2)).
  - Positional Diffusion shows that sentence ordering and image ordering can share a
    model ([arXiv 2303.11120](https://arxiv.org/abs/2303.11120)).
  - Our Qwen3-0.6B PMI stage therefore has no direct published baseline, and its gain must
    be shown by ablation. The README already plans with- and without-LM runs.
- **Geometry.** A 4–6 mm strip at 10–12 pt carries about 1–3 glyph widths per line.
  - Most words span 2–4 strips, so an LM over a *single* join sees only fragments of
    characters on each side.
  - The signal accumulates over the roughly 40–60 text lines of a page. Summing per-line
    evidence over all lines is what makes it strong (design inference).
- **VLMs as verifiers.**
  - Jigsaw-Puzzles (2025): Gemini-2.5-Pro 77.14% overall, but 30% on order restoration
    ([arXiv 2505.20728](https://arxiv.org/abs/2505.20728)).
  - JigShape (2026): sharp drops as puzzle size grows
    ([HF](https://huggingface.co/papers/2607.27670)).
  - ShredBench: performance collapses on nonsense text, so models rely on semantic priors.
    For forensic use this is dangerous: a VLM will prefer *plausible* text over *true*
    text.
  - Use only as a pairwise or triple tie-breaker on low-margin joins, run locally, and log
    it as evidence. Never let it override strong pixel evidence.

---

## 5. State-of-the-art table (D1/D2/D3)

Protocol unless noted:
- Paixão et al. literature metric, which is our `literature_accuracy`.
- Strips upright (orientation given).
- Exact Concorde solve.
- Single-page numbers are the per-page mean ± sd over all pages. Multi-page numbers are one
  instance with all pages of the dataset mixed (k = N_docs).

### Single-page (k = 1)

| Method | D1 (60 pp) | D2 (20 pp) | D3 (100 pp) | Source |
|---|---|---|---|---|
| DeepRec-CL / "Paixão-b" (SIBGRAPI 2018, retrained on CDIP) | **96.78 ± 4.44** | 94.78 ± 6.78 | — | [CVPR 2020 Table 1](https://arxiv.org/abs/2003.10063) |
| DeepRec-ML (CVPR 2020, d=128) | 93.14 ± 12.93 (text says ± 12.88) | **95.39 ± 6.02** | — | CVPR 2020 Table 1 |
| DeepRec-ML, d=8 (best of a sensitivity sweep, optimistic) | 94.57 | 97.27 | — | CVPR 2020 §5.3 |
| DeepRec-CL (SIBGRAPI 2018, original, trained on ISRI) | — | "94.58% average" (dataset scope per abstract) | — | [deeprec-sib18 README](https://github.com/thiagopx/deeprec-sib18) |
| DeepRec-CL (PR 2020, cross-database) | figure only | figure only | figure only (Fig. 8: 32/100 pages perfect, 5 below 70%) | [PR 2020 §5.1](https://arxiv.org/abs/2007.00779) |
| Paixão TIFS 2018 (character shapes) | 71.85 ± 23.14 | 83.83 ± 18.12 | — | CVPR 2020 Table 1 |
| Marques & Freitas (colour + nearest neighbour) | 29.18 ± 17.43 | 8.05 ± 6.60 | — | CVPR 2020 Table 1 |
| Liang & Li (word-path OCR) | <50% mean (figure) | lower than D1 (figure) | — | PR 2020 §5.3 |
| Wu et al. 2026 (DeepRec-CL re-implementation) | — | 94.8 (**different metric**: 1 − misplaced/total) | — | [IJRA 2026 §3.2](https://ijra.iaescore.com/index.php/IJRA/article/download/21113/13265) |
| *Ours (current)* | — | about 46 (multi-page, greedy; brief) | — | project |

### Multi-page (all pages mixed)

| Method | D1 (1,370 strips) | D2 (505 strips) | D3 (2,292 strips) | Source |
|---|---|---|---|---|
| DeepRec-CL (Paixão-b) | **97.08** | 95.24 | ≈ **90.4** (derived: 220 errors of 2,291 adjacencies), shown as ">90%" in Fig. 6 | CVPR 2020 §5.2; [CTD 2023 §4–5](https://sol.sbc.org.br/index.php/ctd/article/download/24845/24666); [PRL 2022](https://aminer.org/pub/634da4a990e50fcafd84a187/a-human-in-the-loop-recommendation-based-framework-for-reconstruction-of-mechanically) |
| DeepRec-ML | 94.81 | **97.22** | — | CVPR 2020 §5.2 |
| DeepRec-CL + human review of 25% of joins (OPT-R) | — | — | ≈ 94.2 (+3.80 pp) | CTD 2023 §5 |
| DeepRec-CL with greedy NN instead of Concorde | decays with k (figure) | decays with k | decays with k | PR 2020 Fig. 14 |
| *Ours (current)* | — | about 46 | — | project |

Caveats:
- The D3 multi-page ≈90.4% is my derivation from "87 pairs corrected of 220 mistakes, +3.80
  pp". 87/0.038 ≈ 2,290 adjacencies, which matches n−1 = 2,291. The exact model and k of
  that run are not stated in the summary I read **[partially verified]**.
- PR 2020 reports multi-page results only as figures (mean and 95% CI); no table was found.
- All published numbers assume known orientation. Ours estimates orientation, so a fair
  comparison needs our score with orientation given **and** with orientation estimated.

---

## 6. Ranked recommendations for this project

Expected gains are on D2 literature accuracy relative to our current pipeline. They are
judgement calls informed by the evidence above, not measurements.

| # | What | Why (evidence) | Expected gain | Risk | Cost | Scales to 50k? |
|---|---|---|---|---|---|---|
| 1 | **Learned edge-compatibility scorer, self-supervised on synthetic Serbian pages**, DeepRec-ML style: two encoders (right edge, left edge), 32×32 or 32×64 windows sampled along the cut, ±10 px vertical shift, contrastive or InfoNCE loss. Train on rendered Serbian Cyrillic and Latin administrative documents with our generator's cut and scan artefacts; validate on D1/D2/D3 cross-dataset | This alone takes the literature from 8–72% to 93–97% ([CVPR 2020](https://arxiv.org/abs/2003.10063); [PR 2020](https://arxiv.org/abs/2007.00779)); also reproduced independently ([Wu 2026](https://ijra.iaescore.com/index.php/IJRA/article/download/21113/13265)) | Very large: 46 → about 90–95 | Domain gap (Cyrillic; our scans differ); training must use 64-px windows to separate vo/wo-type ambiguities (PR 2020 Fig. 12) | Medium (days; GPU or MPS; small CNN) | **Yes**: O(n) embeddings + ANN |
| 2 | **Replace greedy path cover with a global solver**: LKH-3 on a sparse top-k candidate graph; orientation as an AGTSP (two views per strip cluster), or fixed orientation + ATSP | Greedy NN decays with page count, while an exact solver stays flat (PR 2020 Fig. 14); LKH-3 handles GTSP at 10⁴ clusters ([Helsgaun](https://opus4.kobv.de/opus4-mpc/frontdoor/index/index/year/2024/docId/87)) | Large: +3–10 pp on multi-page | LKH licence wording unverified; candidate set must contain the true neighbour (measure top-k recall) | Low–medium | **Yes**, with blocking; Concorde **no** |
| 3 | **Text-line consistency as a hard or soft constraint**: per strip, extract the y-positions of text-line baselines and x-heights; a true join must align line grids (after the vertical shift). Use it both as a feature and as a blocking key for page clustering | Text-line methods alone are ambiguous ([PR 2020 §2](https://arxiv.org/abs/2007.00779)), but as a *filter* they remove most impostors across pages; Son et al.'s consistency-constraint idea | Medium: big for multi-page and page clustering | Strips with no text lines (blank or margins) | Low | **Yes**: O(n) hashing |
| 4 | **Multi-document and page clustering before solving** (blocking): paper tint, line pitch, baseline phase, font metrics, strip width, scan batch or bag ID; then community detection on mutual-best-buddy graphs | Paikin & Tal multi-puzzle seeding; Madain 2022; Stasi and DARPA experience that physical locality helps | Medium for accuracy; **essential** for scale | Wrong merges propagate; must be soft (allow cross-block re-solve) | Medium | **Required** for 50k |
| 5 | **Keep the LM PMI re-scorer as stage 2, but aggregate over all lines and apply only to the top-k ambiguous candidates**; char-level OCR of each strip's boundary columns; report the ablation | Novel (no published baseline); text-heavy government documents are where it should help; MLLM evidence shows that semantic priors can mislead | Small–medium (+1–3 pp on hard text pages) | LM prefers plausible over true text; OCR of half-glyphs is unstable ([PR 2020](https://arxiv.org/abs/2007.00779)) | High compute: limit to about 2–5% of pairs | Only if restricted to ambiguous pairs |
| 6 | **Test-time self-training on the real pile**: take mutual-best, high-margin joins from the real scans as pseudo-positives and fine-tune the scorer (new idea, not found in the literature) | Cross-database transfer is the dominant error source (D3 hardest; Chinese 86.5%) | Medium on real Serbian scans | Confirmation bias; must hold out a labelled real set | Medium | Yes |
| 7 | **Human-in-the-loop review of flagged joins** (uncertainty and optimality-gap recommender), with the solution re-solved under the human constraints | 25% workload gives about 40% error reduction on D3 ([PRL 2022](https://aminer.org/pub/634da4a990e50fcafd84a187/a-human-in-the-loop-recommendation-based-framework-for-reconstruction-of-mechanically)); accountability needs auditable evidence anyway | +3–5 pp effective; makes ≥95% realistic on hard pages | Human effort; needs a review UI | Medium | Yes (workload grows linearly; prioritise) |
| 8 | Per-page local refiner: DiffAssemble or Positional-Diffusion-style ordering inside each page (≤60 strips), or plain exact solve per page | Learned set ordering works at ≤900 pieces ([DiffAssemble](https://cvpr.thecvf.com/media/cvpr-2024/Slides/30390.pdf)) | Small (an exact per-page solve already gives this) | Low value over LKH | High | Only per page |
| 9 | VLM verifier on the final few-percent low-margin joins (local model only) | Weak evidence of seam reasoning ([ShredBench](https://arxiv.org/html/2604.23813v2), [Jigsaw-Puzzles](https://arxiv.org/abs/2505.20728)) | Small, uncertain | Hallucinated plausibility; privacy if remote | Medium | **No** beyond a few thousand checks |
| 10 | Hand-crafted extras: MGC-style gradient compatibility ([Gallagher](https://mlanthology.org/cvpr/2012/gallagher2012cvpr-jigsaw)) and physical cut-profile matching (edge wobble, blade nicks) as extra features for stage 2 | Cheap; complementary to the learned scorer on blank cuts | Small | Low | Low | Yes |

Does not scale to 50,000 strips:
- Any per-pair CNN (DeepRec-CL, JigsawNet): about 2.5×10⁹ ordered pairs, ×4 with flips.
- Concorde or any dense-matrix exact solve.
- Gumbel-Sinkhorn or any full n×n learned permutation.
- Positional Diffusion and DiffAssemble on the whole pile.
- OCR word-path sampling (Liang & Li).
- VLM checks beyond a small set.

Evaluation hygiene, so the result survives scrutiny:
- Report `literature_accuracy` (Paixão metric) for comparability **and** strict
  `neighbor_accuracy`, both with orientation given and with it estimated.
- Report per-page mean ± sd *and* pooled numbers, with bootstrap CIs over pages.
- Use the paired t-test against the baseline per page, as CVPR 2020 Table 2 does.
- Do not tune on D1/D2/D3. Those are test sets, and the Paixão protocol is
  cross-database. Pick hyperparameters on synthetic or held-out data, not by sweeping on
  the test set (the d=8 results show how a sweep inflates numbers).
- Keep a separate, physically shredded Serbian test set with ground truth, built per
  `model1_reassembly/docs/physical_protocol.md`, that is never used for training or tuning.

---

## 7. Not verified, or not found

- Exact numeric multi-page curves from PR 2020 (figures only), and its D3 single-page mean.
- SIBGRAPI 2018's own D1/D2 split numbers. Only the abstract's "94.58% average" was seen.
- LKH-3 licence text: the site was unreachable.
- Fragment counts for Breaking Bad, Jigsaw and Positional Diffusion. These come from
  memory or secondary pages.
- Internals of the DARPA winner's software: no primary paper found.
- The SIVP 2025 XAI paper and the TEVC 2025 coevolutionary GA: abstracts not accessible.
- Semantic Scholar rate-limited the citation list of PR 2020, so a 2021–2026 paper citing
  only PR 2020 may be missing. I found none through other searches.
