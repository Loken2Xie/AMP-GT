# AMP-GT: A Structure-Constrained Graph Transformer Integrating Protein Language Models for Antimicrobial Peptide Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Status:** Under Review · Code & data will be fully released upon acceptance.

Official implementation of **AMP‑GT**, a structure‑constrained graph transformer that combines ESM‑2 protein language model embeddings with ESMFold‑predicted 3D structures for antimicrobial peptide (AMP) prediction. The framework also provides **Perturbation‑based Edge Importance (PEI)** for interpretable analysis of residue‑residue interactions.

## Overview

- **Model:** Structure‑constrained Graph Transformer that limits multi‑head attention to residue pairs whose Cα distance ≤ 8 Å.
- **Input:** Amino acid sequence → ESM‑2 residue‑level embeddings (1280‑dim) + ESMFold‑predicted 3D coordinates.
- **Output:** Probability of antimicrobial activity.
- **Interpretability:** PEI quantifies the contribution of each residue‑pair contact to the final prediction.

![Framework illustration](docs/framework.png)  
*(Figure 1: AMP‑GT workflow.)*

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/AMP-GT.git
cd AMP-GT

2. Create and activate a conda environment (recommended)
conda create -n ampgt python=3.9 -y
conda activate ampgt

3. Install PyTorch (select the command matching your CUDA version)
# CUDA 11.8
conda install pytorch==2.0.0 torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
# Or CPU only
# conda install pytorch==2.0.0 torchvision torchaudio cpuonly -c pytorch

4. Install remaining dependencies
pip install -r requirements.txt

Quick Start
Training
bash
# Train the recommended AMP‑GT‑Contact model on the AMP dataset
python train.py --dataset AMP --model contact --batch_size 32 --epochs 30
The script performs 5‑fold cross‑validation, selects the best model by validation MCC, and saves checkpoints.

Evaluation
bash
python evaluate.py --dataset AMP --checkpoint_dir checkpoints/
Reports Accuracy, Precision, Recall, F1‑score, and Matthews Correlation Coefficient (MCC).

PEI Interpretability Analysis
bash
python interpret_pei.py --dataset AMP --model_ckpt checkpoints/best_model.pt --output_dir results/pei
Generates residue‑pair importance heatmaps, confidence‑stratified interaction profiles, and enrichment tables.

Repository Structure
text
AMP-GT/
├── data/                  # Data loading, preprocessing, embedding/structure extraction
├── models/                # Model definitions (AMP‑GT‑Contact, AMP‑GT‑KNN, Baseline‑ESM2)
├── train.py               # Training entry point
├── evaluate.py            # Evaluation and metrics
├── interpret_pei.py       # PEI attribution analysis
├── utils/                 # Helper functions (metrics, visualisation, etc.)
├── notebooks/             # Jupyter notebooks for result reproduction (post‑publication)
├── requirements.txt       # Python dependencies
├── LICENSE                # MIT License
└── README.md
Data
The benchmark datasets (AMP, ABP, AFP) are curated from public databases: DBAASP, Peptipedia, UniProt, APD3, and iAMPCN.

Pre‑processed data (ESM‑2 embeddings and ESMFold‑predicted structures) will be deposited on Zenodo upon acceptance. An anonymized data package can be made available to reviewers upon request.

Citation
If you use this code, please cite the forthcoming paper. The full BibTeX will appear after publication.

bibtex
@article{ampgt2025,
  title   = {AMP-GT: A Structure-Constrained Graph Transformer Integrating Protein Language Models for Antimicrobial Peptide Prediction},
  author  = {To be announced},
  journal = {Under review},
  year    = {2025},
}
A permanent code DOI (Zenodo) will be added after release.

License
This project is licensed under the MIT License – see the LICENSE file.

Acknowledgements
We thank the developers of ESM‑2, ESMFold, and CD‑HIT.
Funding information will be included in the final version.
