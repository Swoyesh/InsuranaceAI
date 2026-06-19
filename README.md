# Auto Insurance Damage AI

Computer vision pipeline for instant car repair cost estimation from phone photos.

## Project Overview

- **Goal:** 4-6 phone photos of damaged car → repair cost estimate + uncertainty
- **Customer:** Collision body shops (wedge strategy before insurers)
- **Timeline:** 4-week MVP (Jun 22 - Jul 20)
- **Tech:** PyTorch, SAM segmentation, calibrated cost regression, multi-view fusion

## Pipeline Stages

1. Image quality gate (reject garbage photos)
2. Car part segmentation (~25 parts via SAM)
3. Damage detection per part (two-headed: type + severity)
4. Multi-view fusion (link same part across photos)
5. Cost regression (calibrated uncertainty)
6. Fraud signal detection

## Getting Started

```bash
# Create conda environment
conda env create -f environment.yml
conda activate insurance-damage-ai

# Download datasets (see notebooks/01_eda.ipynb)
# Run Jupyter and start with EDA
jupyter notebook notebooks/
```

## Project Structure

```
├── data/
│   ├── cardd/           # Damage detection dataset
│   └── vehicleid/       # Additional vehicle damage images
├── notebooks/           # Analysis & experiments
├── src/                 # Model code
└── environment.yml      # Conda environment spec
```

## Data & Resources

- **CarDD**: 4k images, 6 damage types, segmentation masks ([GitHub](https://github.com/Xiaolong-RAN/CarDD_domains))
- **VehiDE**: 9k vehicle damage images

## Status

- **Day 1 (Jun 15):** Folder creation ✓
- **Day 2 (Jun 17):** Conda env, CarDD download, EDA notebook (IN PROGRESS)
- **Week 1 (Jun 22+):** Segmentation + damage classifier

