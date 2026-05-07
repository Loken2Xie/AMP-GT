# AMP-GT: A Structure-Constrained Graph Transformer Integrating Protein Language Models for Antimicrobial Peptide Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Status:** Under Review · Code & data will be fully released upon acceptance.

Official implementation of **AMP‑GT**, a structure‑constrained graph transformer that combines ESM‑2 protein language model embeddings with ESMFold‑predicted 3D structures for antimicrobial peptide (AMP) prediction. The framework also provides **Perturbation‑based Edge Importance (PEI)** for interpretable analysis of residue‑residue interactions.

## Overview

- **Model:** Structure‑constrained Graph Transformer that limits multi‑head attention to residue pairs whose Cα distance ≤ 8 Å.
- **Input:** Amino acid sequence → ESM‑2 residue‑level embeddings (1280‑dim) + ESMFold‑predicted 3D coordinates.
- **Output:** Probability of antimicrobial activity.
- **Interpretability:** PEI quantifies the contribution of each residue‑pair contact to the final prediction.


## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/AMP-GT.git
cd AMP-GT
2. Create and activate a conda environment (recommended)
bash
conda create -n ampgt python=3.9 -y
conda activate ampgt
3. Install PyTorch (select the command matching your CUDA version)
bash
# CUDA 11.8
conda install pytorch==2.6.0 torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
# Or CPU only
# conda install pytorch==2.6.0 torchvision torchaudio cpuonly -c pytorch
4. Install remaining dependencies
bash
pip install -r requirements.txt
Key dependencies: torch, torch-geometric, fair-esm, numpy, pandas, scikit‑learn, matplotlib, umap‑learn, biopython, tqdm.

Data Preparation
The raw FASTA files must go through the following pipeline to produce the features and labels required by the model.
All paths are pre‑configured inside the scripts. If you need different input/output locations, edit the scripts directly.

Step 1: Extract ESM‑2 residue‑level embeddings
Place your FASTA files in the esm2_input/ directory, then run the embedding extraction script (ESM‑2 model path is hard‑coded).
The script will generate embeddings in the directory expected by the downstream steps.

Step 2: Predict 3D structures with ESMFold
Place your FASTA files in the ESMFold_input/ directory, then run the structure prediction script.
PDB files will be placed in the designated folder automatically.

Step 3: Generate label files
bash
python code/generate_labels.py
This script reads the PDB files and produces the labels needed for training (output folder is pre‑set).

Step 4: Build contact graphs
bash
python code/contact_graph_build.py
Constructs residue‑residue contact graphs based on the PDB files and ESM‑2 embeddings. Outputs go to a pre‑defined directory.

Step 5: Split graph data into edge features and indices
bash
python code/move_edge_feature_indices.py
Reorganises the generated graph files so the model can ingest them directly.

After completing these steps, your directories should contain:

all_combined_features_npy/ – ESM‑2 embeddings

contact_edge_feature/ – edge features (e.g., inverse distances)

contact_edge_indices/ – topology indices (source‑target pairs)

label/ – binary labels for each peptide

You are now ready to train.

Quick Start
Training
bash
python GTransformer.py \
    --esm2_features_dir ./all_combined_features_npy/ \
    --edge_features_dir ./contact_edge_feature/ \
    --edge_indices_dir ./contact_edge_indices/ \
    --labels_dir ./label/ \
    --output_dir ./checkpoints/ \
    --epochs 100 \
    --batch_size 16 \
    --k_neighbors 10 \
    --device 1
The script runs the full training loop (including cross‑validation if enabled) and saves the best model checkpoint in checkpoints/.

Prediction
Once you have a trained model (e.g., final_best_model.pth), predict on new data using the same preprocessing steps to obtain the required feature directories, then run:

bash
python predict_with_model.py \
    --model_weights_path ./checkpoints/final_best_model.pth \
    --esm2_features_dir ./all_combined_features_npy/ \
    --edge_features_dir ./contact_edge_feature/ \
    --edge_indices_dir ./contact_edge_indices/ \
    --output_dir ./prediction_results/ \
    --k_neighbors 10 \
    --batch_size 4
Predictions will be saved in prediction_results/.

Evaluation & Interpretability (PEI)
Dedicated scripts for calculating evaluation metrics (Accuracy, MCC, etc.) and for performing Perturbation‑based Edge Importance analysis will be added prior to publication. For now, evaluation metrics can be extracted from the training logs, and PEI analysis can be performed by adapting the perturbation logic from the model code.

Repository Structure
The project is organised into two main pipelines under the root directory:

trans/ – Training pipeline
Contains all data preparation steps and model training. The model_power_weights folder stores trained weights.

text
trans/
├── ABP/                         # Antibacterial peptide data subset
├── AFP/                         # Antifungal peptide data subset
├── AMP/                         # General antimicrobial peptide data
├── all_combined_features_npy/   # Merged feature vectors (NumPy .npy)
├── code/                        # Processing scripts (graph build, labels, etc.)
├── edge_feature/                # Edge features for graph construction
├── edge_indices/                # Edge indices (connectivity) for graphs
├── esm2_input/                  # ESM‑2 input sequences (FASTA)
├── esm2_output/                 # ESM‑2 generated embeddings
├── esmfold_input/               # ESMFold input sequences
├── esmfold_output/              # ESMFold predicted structures (PDB)
├── graph_features/              # Graph representations of peptides
├── label/                       # Class labels
├── model_power_weights/          # Trained model checkpoint files
├── README.md
├── requirements.txt
└── trans_results/               # Training logs and intermediate outputs
prediction/ – Inference pipeline
Mirrors the same preprocessing structure but uses a trained model to produce predictions. The prediction_results folder contains the final output.

text
prediction/
├── ABP/
├── AFP/
├── AMP/
├── all_combined_features_npy/
├── code/
├── edge_feature/
├── edge_indices/
├── esm2_input/
├── esm2_output/
├── esmfold_input/
├── esmfold_output/
├── graph_features/
├── label/
├── prediction_results/          # Model predictions (probabilities, classes)
├── README.md
└── requirements.txt
Note: Both pipelines share the same preprocessing workflows. The only structural difference is that trans/ contains model_power_weights (trained weights) while prediction/ contains prediction_results (inference outputs).

Data
Benchmark datasets are curated from public databases:
DBAASP, Peptipedia, UniProt, APD3, and iAMPCN.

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
