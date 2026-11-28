# AMP-GT-ASRL: A Structure-Constrained Graph Transformer for Antimicrobial Peptide Prediction

## Overview

This repository provides the implementation of **AMP-GT-ASRL**, a structure-constrained graph Transformer framework that integrates protein language model representations with protein structural information for antimicrobial peptide (AMP) prediction.

The framework combines residue-level sequence representations extracted using ESM-2 with spatial relationships derived from AlphaFold2-predicted protein structures. Adaptive Spatial Relation Learning (ASRL) is incorporated into the graph Transformer to model spatial information during attention computation.

The repository also includes implementations of the baseline AMP-GT model and several graph-based comparison models, including Graph Attention Network (GAT), Graph Convolutional Network (GCN), and K-nearest neighbor (KNN) graph Transformer models.

The task is formulated as a binary classification problem:

- **AMP:** Antimicrobial peptide
- **Non-AMP:** Non-antimicrobial peptide

## Model Architecture

### AMP-GT-ASRL

AMP-GT-ASRL integrates protein sequence representations and structural relationships at the residue level.

The main components include:

1. **Sequence representation:** Residue-level embeddings extracted using the pretrained ESM-2 model (`esm2_t33_650M_UR50D`).
2. **Structural graph construction:** Residues are represented as graph nodes, and spatial contacts are represented as graph edges based on Cα distances.
3. **Adaptive Spatial Relation Learning:** Radial basis function (RBF) encoding and learnable spatial bias are incorporated into the attention mechanism to model spatial relationships.
4. **Graph Transformer:** Global attention is used to aggregate information from residue representations and structural relationships.
5. **Classification:** Graph-level representations are used to predict whether a peptide is an AMP or Non-AMP.

The ASRL implementation supports two spatial components:

- RBF-based spatial encoding (`--use_rbf`)
- Learnable spatial bias (`--use_spatial_bias`)

Both options should be enabled when reproducing the complete AMP-GT-ASRL configuration.

### Other Implemented Models

The repository also provides the following comparison models:

| Model | Description |
|---|---|
| AMP-GT | Contact-graph Transformer without the complete ASRL configuration |
| AMP-GT-ASRL | Contact-graph Transformer with adaptive spatial relation learning |
| KNN | Graph Transformer using K-nearest neighbor graph construction |
| GAT | Graph Attention Network |
| GCN | Graph Convolutional Network |

## Repository Structure

The main implementation and data directories are organized as follows:

```text
ShiYan/
│
├── code/
│   ├── contact_edge_feature_index.py
│   ├── contact_edge_feature_index_ASRL.py
│   ├── contact_graph_transformer_trans.py
│   ├── contact_graph_transformer_prob.py
│   ├── contact_graph_transformer_ASRL_trans.py
│   ├── contact_graph_transformer_ASRL_prob.py
│   ├── contact_graph_gat_trans.py
│   ├── contact_graph_gat_prob.py
│   ├── contact_graph_gcn_trans.py
│   ├── contact_graph_gcn_prob.py
│   ├── knn_edge_feature_index.py
│   ├── knn_graph_transformer_trans.py
│   ├── knn_graph_transformer_prob.py
│   ├── global_edge_attention.py
│   ├── global_edge_attention_ASRL.py
│   └── move_edge_feature_indices.py
│
├── all_combined_features_npy/
├── alphafold_output/
├── AMP_labels/
│
├── contact_graph_feature/
├── contact_graph_feature_ASRL/
├── contact_edge_feature/
├── contact_edge_feature_ASRL/
├── contact_edge_indices/
├── contact_edge_indices_ASRL/
├── contact_edge_dist_ASRL/
│
├── contact_model_power_weights/
├── contact_model_power_weights_ASRL/
├── results_global/
├── results_global_ASRL/
│
├── prob_all_combined_features_npy/
├── prob_alphafold_output/
├── prob_AMP_labels/
├── prob_contact_graph_feature/
├── prob_contact_graph_feature_ASRL/
├── prob_contact_edge_feature/
├── prob_contact_edge_feature_ASRL/
├── prob_contact_edge_indices/
├── prob_contact_edge_indices_ASRL/
├── prob_contact_edge_dist_ASRL/
├── prob_results_global/
├── prob_results_global_ASRL/
│
├── knn/
│   ├── knn_graph_feature/
│   ├── knn_edge_feature/
│   ├── knn_edge_indices/
│   ├── weights_knn5/
│   ├── results_knn5/
│   ├── prob_knn_graph_feature/
│   ├── prob_knn_edge_feature/
│   ├── prob_knn_edge_indices/
│   └── pred_knn5/
│
├── gat/
│   ├── weights_gat_noedim/
│   ├── results_gat_noedim/
│   └── predict_gat_edim/
│
└── gcn/
    ├── weights_gcn/
    ├── results_gcn/
    └── predict_gat_edim/
```

### Directory Description

| Directory | Description |
|---|---|
| `code/` | Python source code for graph construction, model training, prediction, and attention modules |
| `all_combined_features_npy/` | ESM-2 residue-level feature files for training |
| `alphafold_output/` | AlphaFold2-predicted PDB structures for training |
| `AMP_labels/` | Binary classification labels |
| `contact_graph_feature_ASRL/` | Intermediate graph construction outputs for ASRL |
| `contact_edge_feature_ASRL/` | ASRL contact-edge feature files |
| `contact_edge_indices_ASRL/` | ASRL contact-edge index files |
| `contact_edge_dist_ASRL/` | ASRL residue-pair distance matrices |
| `contact_model_power_weights_ASRL/` | Trained AMP-GT-ASRL model weights |
| `results_global_ASRL/` | AMP-GT-ASRL training and evaluation results |
| `prob_all_combined_features_npy/` | ESM-2 features for prediction |
| `prob_alphafold_output/` | PDB structures for prediction |
| `prob_contact_edge_feature_ASRL/` | ASRL contact-edge features for prediction |
| `prob_contact_edge_indices_ASRL/` | ASRL contact-edge indices for prediction |
| `prob_contact_edge_dist_ASRL/` | ASRL distance matrices for prediction |
| `prob_results_global_ASRL/` | AMP-GT-ASRL prediction results |
| `knn/` | KNN graph construction, training, and prediction files |
| `gat/` | GAT model weights and results |
| `gcn/` | GCN model weights and results |

The directories prefixed with `prob_` are used for prediction data and associated intermediate files.

## Environment Setup

The implementation uses Python and PyTorch-based graph learning libraries.

The main dependencies include:

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- Pandas
- scikit-learn
- Biopython
- tqdm

The graph construction scripts use Biopython to read PDB structures, while the model scripts use PyTorch and PyTorch Geometric for model training and inference.

Activate the Conda environment:

```bash
source ~/miniconda3/bin/activate
conda activate esm_env
```

Make sure that PyTorch and PyTorch Geometric are installed with compatible versions matching the CUDA environment.

The ESM-2 feature extraction stage is not included in the graph construction and model training scripts. Precomputed ESM-2 residue-level feature files must be prepared before running the pipeline.

## Data Preparation

### 1. ESM-2 Features

The model takes precomputed residue-level ESM-2 embeddings as input.

The feature files are stored in NumPy `.npy` format.

Training features:

```text
all_combined_features_npy/
```

Prediction features:

```text
prob_all_combined_features_npy/
```

The expected feature dimension is 1280 per residue.

Each feature file should correspond to a protein sequence and have a filename matching the corresponding PDB structure.

### 2. Protein Structures

AlphaFold2-predicted structures are provided as PDB files.

Training structures:

```text
alphafold_output/
```

Prediction structures:

```text
prob_alphafold_output/
```

The PDB files should correspond to the sequences used to generate the ESM-2 embeddings.

### 3. Labels

Binary classification labels are stored in:

```text
AMP_labels/
```

The training scripts read the corresponding label files for each protein.

For prediction, the input feature files and PDB structures must have matching identifiers.

## Graph Construction

### 1. Contact Graph Construction for AMP-GT

The following script constructs contact graphs from PDB structures:

```bash
python code/contact_edge_feature_index.py \
    -i alphafold_output/ \
    -o contact_graph_feature/ \
    -c 15.0
```

This script extracts residue-level graph edges based on Cα distances.

**Note:** The current implementation of `contact_edge_feature_index.py` enables self-loops and sequentially adjacent residue edges by default. These settings are controlled by the script's command-line options.

### 2. Contact Graph Construction for AMP-GT-ASRL

AMP-GT-ASRL uses a structure-aware graph construction procedure that aligns PDB residue coordinates with ESM-2 sequence positions.

Run:

```bash
python code/contact_edge_feature_index_ASRL.py \
    -i alphafold_output/ \
    -e all_combined_features_npy/ \
    -o contact_graph_feature_ASRL/ \
    -c 15.0
```

For prediction data:

```bash
python code/contact_edge_feature_index_ASRL.py \
    -i prob_alphafold_output/ \
    -e prob_all_combined_features_npy/ \
    -o prob_contact_graph_feature_ASRL/ \
    -c 15.0
```

The ASRL graph construction script generates:

- `*_index.txt`: residue-level edge indices
- `*_attr.txt`: edge features
- `*_dist.txt`: residue-pair distance matrices

The contact threshold is set to 15 Å.

The graph node count is determined by the corresponding ESM-2 feature length. Residues without valid Cα coordinates are handled during graph construction, and unavailable distances are represented by large distance values in the output matrix.

### 3. Organizing Graph Files

The graph construction scripts initially save the generated files in the output directory.

Use `move_edge_feature_indices.py` to organize the graph files into separate directories.

For training:

```bash
python code/move_edge_feature_indices.py \
    -s contact_graph_feature_ASRL/ \
    -f contact_edge_feature_ASRL/ \
    -i contact_edge_indices_ASRL/ \
    -d contact_edge_dist_ASRL/
```

For prediction:

```bash
python code/move_edge_feature_indices.py \
    -s prob_contact_graph_feature_ASRL/ \
    -f prob_contact_edge_feature_ASRL/ \
    -i prob_contact_edge_indices_ASRL/ \
    -d prob_contact_edge_dist_ASRL/
```

The script classifies and moves files according to their suffixes:

| File suffix | Destination |
|---|---|
| `*_attr.txt` | Edge feature directory |
| `*_index.txt` | Edge index directory |
| `*_dist.txt` | Distance matrix directory |

## Model Training

### 1. AMP-GT-ASRL Training

AMP-GT-ASRL is the main model provided in this repository.

Run the following command:

```bash
python code/contact_graph_transformer_ASRL_trans.py \
    --esm2_dir all_combined_features_npy \
    --edge_feat_dir contact_edge_feature_ASRL \
    --edge_idx_dir contact_edge_indices_ASRL \
    --dist_dir contact_edge_dist_ASRL \
    --label_dir AMP_labels \
    --csv_out_dir results_global_ASRL \
    --weights_out_dir contact_model_power_weights_ASRL \
    --info_mode A1 \
    --edge_mode B1 \
    --use_rbf \
    --use_spatial_bias
```

Both `--use_rbf` and `--use_spatial_bias` should be enabled to reproduce the complete ASRL configuration.

The training script supports repeated stratified cross-validation and saves the trained model weights and evaluation results.

The main training parameters include:

| Parameter | Default value |
|---|---:|
| Input feature dimension | 1280 |
| Hidden dimension | 128 |
| Transformer layers | 2 |
| Attention heads | 4 |
| Batch size | 32 |
| Learning rate | 0.0001 |
| Weight decay | 0.00001 |
| Maximum epochs | 30 |
| Cross-validation folds | 5 |
| Repeats | 5 |
| Early stopping patience | 8 |
| Random seed | 1234 |

The training procedure selects the best model according to validation MCC and saves the corresponding model weights.

The output directories are:

```text
results_global_ASRL/
contact_model_power_weights_ASRL/
```

### 2. AMP-GT Training

The baseline AMP-GT model can be trained using:

```bash
python code/contact_graph_transformer_trans.py \
    --esm2_dir all_combined_features_npy \
    --edge_feat_dir contact_edge_feature \
    --edge_idx_dir contact_edge_indices \
    --label_dir AMP_labels \
    --csv_out_dir results_global \
    --weights_out_dir contact_model_power_weights
```

This script trains the baseline Contact Graph Transformer without explicitly enabling the complete ASRL configuration.

## Model Prediction

### 1. AMP-GT-ASRL Prediction

After training, use the saved model weights to predict new sequences.

```bash
python code/contact_graph_transformer_ASRL_prob.py \
    --model_weights_path contact_model_power_weights_ASRL/rep1_fold1.pt \
    --esm2_features_dir prob_all_combined_features_npy \
    --edge_features_dir prob_contact_edge_feature_ASRL \
    --edge_indices_dir prob_contact_edge_indices_ASRL \
    --dist_dir prob_contact_edge_dist_ASRL \
    --output_dir prob_results_global_ASRL \
    --info_mode A1 \
    --edge_mode B1 \
    --use_rbf \
    --use_spatial_bias \
    --threshold 0.5
```

The prediction script loads the specified model checkpoint and processes the input protein graphs.

The default classification threshold is 0.5.

The output directory is:

```text
prob_results_global_ASRL/
```

The prediction results are saved in CSV format.

### 2. AMP-GT Prediction

For the baseline AMP-GT model:

```bash
python code/contact_graph_transformer_prob.py \
    --model_weights_path contact_model_power_weights/rep1_fold1.pt \
    --esm2_features_dir prob_all_combined_features_npy \
    --edge_features_dir prob_contact_edge_feature \
    --edge_indices_dir prob_contact_edge_indices \
    --output_dir prob_results_global \
    --threshold 0.5
```

## Additional Graph-Based Models

The repository also includes KNN, GAT, and GCN implementations for comparison.

### 1. KNN Graph Construction

Construct KNN graphs for training data:

```bash
python code/knn_edge_feature_index.py \
    -i alphafold_output/ \
    -o knn/knn_graph_feature/ \
    -k 5
```

Construct KNN graphs for prediction data:

```bash
python code/knn_edge_feature_index.py \
    -i prob_alphafold_output/ \
    -o knn/prob_knn_graph_feature/ \
    -k 5
```

Organize the training graph files:

```bash
python code/move_edge_feature_indices.py \
    -s knn/knn_graph_feature/ \
    -f knn/knn_edge_feature/ \
    -i knn/knn_edge_indices/
```

Organize the prediction graph files:

```bash
python code/move_edge_feature_indices.py \
    -s knn/prob_knn_graph_feature/ \
    -f knn/prob_knn_edge_feature/ \
    -i knn/prob_knn_edge_indices/
```

### 2. KNN Model Training

```bash
python code/knn_graph_transformer_trans.py \
    --esm2_dir all_combined_features_npy \
    --edge_feat_dir knn/knn_edge_feature \
    --edge_idx_dir knn/knn_edge_indices \
    --label_dir AMP_labels \
    --edge_tag knn5 \
    --csv_out_dir knn/results_knn5 \
    --weights_out_dir knn/weights_knn5
```

### 3. KNN Model Prediction

```bash
python code/knn_graph_transformer_prob.py \
    --model_weights_path knn/weights_knn5/rep1_fold1.pt \
    --esm2_features_dir prob_all_combined_features_npy \
    --edge_indices_dir knn/prob_knn_edge_indices \
    --edge_features_dir knn/prob_knn_edge_feature \
    --output_dir knn/pred_knn5 \
    --edge_tag knn5 \
    --threshold 0.5
```

### 4. GAT Model Training

```bash
python code/contact_graph_gat_trans.py \
    --esm2_dir all_combined_features_npy \
    --edge_feat_dir contact_edge_feature \
    --edge_idx_dir contact_edge_indices \
    --label_dir AMP_labels \
    --csv_out_dir gat/results_gat_noedim \
    --weights_out_dir gat/weights_gat_noedim \
    --seed 1234
```

### 5. GAT Model Prediction

```bash
python code/contact_graph_gat_prob.py \
    --model_weights_path gat/weights_gat_noedim/rep1_fold1.pt \
    --esm2_features_dir prob_all_combined_features_npy \
    --edge_indices_dir prob_contact_edge_indices \
    --edge_features_dir prob_contact_edge_feature \
    --output_dir gat/predict_gat_edim \
    --gat_use_edge_attr
```

### 6. GCN Model Training

```bash
python code/contact_graph_gcn_trans.py \
    --esm2_dir all_combined_features_npy \
    --edge_feat_dir contact_edge_feature \
    --edge_idx_dir contact_edge_indices \
    --label_dir AMP_labels \
    --csv_out_dir gcn/results_gcn \
    --weights_out_dir gcn/weights_gcn
```

### 7. GCN Model Prediction

```bash
python code/contact_graph_gcn_prob.py \
    --model_weights_path gcn/weights_gcn/rep1_fold1.pt \
    --esm2_features_dir prob_all_combined_features_npy \
    --edge_indices_dir prob_contact_edge_indices \
    --edge_features_dir prob_contact_edge_feature \
    --output_dir gcn/predict_gat_edim
```

## Output Files

The training scripts save model checkpoints and evaluation results.

Typical outputs include:

- Model checkpoint files (`.pt`)
- Per-fold evaluation results (`.csv`)
- Summary evaluation metrics (`.csv`)

The prediction scripts save classification results in CSV format.

For the Transformer prediction scripts, the output contains the protein identifier, prediction logit, prediction probability, and predicted label.

The classification threshold can be specified using the `--threshold` argument.

## Notes

1. **ESM-2 features must be prepared in advance.** The current repository scripts consume precomputed `.npy` feature files.
2. **PDB structures must correspond to the ESM-2 feature files.** Consistent sequence identifiers are required for graph construction.
3. **ASRL requires distance matrices.** Make sure that the distance files are generated and placed in the corresponding directory before training or prediction.
4. **Enable both ASRL components.** Use `--use_rbf` and `--use_spatial_bias` for the complete AMP-GT-ASRL configuration.
5. **Use consistent graph settings.** The graph construction parameters and file naming conventions must match the model training and prediction scripts.
6. **Prediction uses a specified checkpoint.** The prediction commands shown above load one model checkpoint at a time.
7. **The provided commands use example paths and filenames.** Adjust the input directories and checkpoint paths according to your own data organization.

## Citation

If you use this code in your research, please cite the corresponding AMP-GT-ASRL publication:

> Xie G, et al. AMP-GT-ASRL: A Structure-Constrained Graph Transformer Integrating Protein Language Models for Antimicrobial Peptide Prediction.

Please refer to the publication for the complete bibliographic information.

## Contact

For questions about the implementation or the research, please contact the corresponding author.

