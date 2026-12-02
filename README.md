# ESM-2 Zero-Shot Variant Effect Prediction — EGFR/BRAF

> Local reproduction of protein language model scoring on clinically relevant oncogenic variants. Runs entirely on a consumer GPU (RTX 5070 Ti 16GB, WSL2 + PyTorch cu128).

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-cu128-ee4c2c)](https://pytorch.org/)
[![ESM-2 150M](https://img.shields.io/badge/ESM--2-150M-green)](https://github.com/facebookresearch/esm)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

### Question
Can a protein language model (ESM-2 150M), without any cancer-specific training, distinguish oncogenic driver variants from benign polymorphisms using only its masked-language-model likelihood?

### Method
- **Model:** `esm2_t30_150M_UR50D` (Facebook AI Research, via `fair-esm`), run locally with `model.cuda()`
- **Scoring:** masked position `pos` → `score = logP(alt) - logP(ref)` (logLR). More negative = more deleterious (model "expects" WT).
- **Sequences:** fetched live from UniProt REST API (`P00533` EGFR, `P15056` BRAF, + `P31749` AKT1, `P12931` SRC, `P00519` ABL1 for embedding similarity map)
- **Variants (n=7, curated, UniProt numbering = clinical numbering verified):**

| Gene | Variant | Clin. significance | logLR (ESM-2 150M) |
|------|---------|-------------------|-------------------|
| EGFR | G719S   | oncogenic driver  | **-5.74** |
| EGFR | S768I   | oncogenic driver  | **-4.03** |
| EGFR | T790M   | resistance / oncogenic | **-4.00** |
| EGFR | L858R   | oncogenic driver (most common) | **-10.70** |
| EGFR | L861Q   | oncogenic driver  | **-4.50** |
| BRAF | V600E   | oncogenic driver  | **-0.72** |
| EGFR | R521K (rs2227983) | benign polymorphism | **-0.18** |

> Reference residues verified against UniProt FASTA (e.g. EGFR 719=G, 858=L, BRAF 600=V). See `variant_zeroshot.py` assertion.

### Results

#### 1. Kinase embedding similarity (mean-pooled, 640-d)
![Kinase similarity](resultats_2026-11-30/kinase_similarity.png)
*Mean-pooled ESM-2 embeddings for 5 human kinases (1210 aa EGFR full-length → 0.92-1.00 cosine). Dilution by non-kinase domains is expected — see Limitations.*

#### 2. Per-residue signal on EGFR (norm of 640-d embedding)
![Per-residue signal](resultats_2026-11-30/egfr_per_residue.png)
*Raw L2 norm per position, ESM-2 150M. Noisy baseline — not a conservation score, shown for completeness. Trough ~700-968 overlaps intracellular kinase domain (712-968).*

#### 3. Zero-shot variant effect (main result)
![Variant zer](resultats_2026-11-30/variant_zeroshot.png)
*All 5 EGFR oncogenic variants strongly negative vs benign R521K near zero. AUC = 1.00 on n=7 (proof-of-concept, not a claim). Note BRAF V600E weak signal (-0.72) — key open question.*

**CSV:** `resultats_2026-11-30/variant_scores.csv` (all scores reproducible via `python variant_zeroshot.py`)

### Reproduce
```bash
# WSL2 Ubuntu, conda env bioai (python 3.11), PyTorch cu128
conda activate bioai
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install fair-esm transformers accelerate biopython matplotlib

python kinase_esm.py        # downloads UniProt FASTAs, writes kinase_similarity.png + egfr_per_residue.png + kinase_embeddings.npy
python variant_zeroshot.py  # writes variant_scores.csv + variant_zeroshot.png
```

First run downloads ESM-2 weights (~600 MB) to `~/.cache/torch/hub/checkpoints/`.

Hardware tested: **RTX 5070 Ti 16GB** (`CUDA: True`, driver 620.73, CUDA 13.5) — ESM-2 150M < 2GB VRAM, full-length EGFR (1210 aa) fits. 650M also fits for next step.

### Limitations & honesty
- **n=7, 1 benign only → AUC illustrative.** Real benchmark needs 50-200 curated ClinVar (pathogenic) + gnomAD (benign) per gene.
- **Mean-pooling dilutes biology.** Full-protein average hides domain signal. Next: restrict to kinase domain (EGFR 712-968) or aligned-position similarity.
- **Per-residue norm is not a conservation metric** — shown as raw model signal only.
- **V600E under-called (-0.72).** Suggests 150M capacity/context limit — to test with ESM-2 650M/3B and AlphaMissense comparison.
- **T790M is context-dependent** (acquired resistance) — labeled oncogenic for simplicity.

### Next steps
- [ ] Build ClinVar/gnomAD curated set (50+50) → ROC curve
- [ ] ESM-2 650M rerun on same 7 variants
- [ ] Kinase-domain-only embeddings
- [ ] ColabFold/ESMFold on EGFR L858R vs WT (pLDDT/RMSD)

### Repo structure
```
.
├── kinase_esm.py           # 5 kinases → embeddings + 2 figures
├── variant_zeroshot.py     # 7 variants → logLR + CSV + barplot
├── test_esm.py             # minimal GPU sanity check
├── resultats_2026-11-30/    # generated PNGs + CSV (commit these for visibility)
└── README.md
```

### Author
Martaud Louis — L2 Biology, France, Nantes. Learning bio-AI with local GPU. Open to L3 internship on AI × protein / clinical genomics. Contact via GitHub Issues.

### Cite / Credits
- ESM-2: Lin et al., *Science* 2023
- UniProt REST API, ClinVar/gnomAD (for next iteration)
- This repo is for learning/reproduction — not clinical advice.
