# PyTorch Implementation of AMHFnet

This repository provides the **official PyTorch implementation** of the AMHFnet model proposed in the following paper:

> **Attention-based multi-head feature-fusion network: A generalised method for hot deformation behaviour prediction in low-alloy steels**
> Engineering Applications of Artificial Intelligence, 2025
> https://doi.org/10.1016/j.engappai.2025.113464

---

## Overview

AMHFnet is a deep learning framework designed for accurate prediction and interpretable modelling through Attention-based multi-head feature-fusion mechanisms.

This repository includes:

* PyTorch implementation of **AMHFnet**
* Model prediction pipeline
* SHAP-based interpretability analysis

---

## Installation

Clone the repository:

```bash
git clone https://github.com/LY-613/AMHFnet.git
cd AMHFnet
```

Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset

The dataset used in this study should be placed in:

```
data/dataset.xlsx
```

Further details regarding dataset construction can be found in the **Supplementary File** of the associated publication.

---

## Usage

### Model Prediction

```bash
python prediction.py
```

### SHAP Visualisation

```bash
python shap_visualisation.py
```

---

## Dependency

Main libraries include:

* PyTorch
* NumPy
* Pandas
* Scikit-learn
* SHAP
* Matplotlib

---

## Acknowledgement and Third-Party Code

Parts of this implementation are inspired by and adapted from the open-source **TabNet** implementation:

https://github.com/dreamquark-ai/tabnet

We gratefully acknowledge the authors for making their work publicly available.

If you use TabNet-related components in academic research, please cite the original work appropriately:

> Arik, S. Ö., & Pfister, T. (2021). TabNet: Attentive Interpretable Tabular Learning. AAAI Conference on Artificial Intelligence.

All rights and intellectual property related to the original TabNet implementation remain with the respective authors.

---

## Citation

If you find this repository useful in your research, please cite:

```
@article{AMHFnet2025,
  title   = {Attention-based multi-head feature-fusion network: A generalised method for hot deformation behaviour prediction in low-alloy steels},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2025},
  doi     = {10.1016/j.engappai.2025.113464}
}
```
