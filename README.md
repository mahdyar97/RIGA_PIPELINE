# RIGA Pipeline

This repository contains the research implementation of **RIGA (Robustness using Imbalance-Resilient Generative Augmentation)**, a pipeline for addressing class imbalance and uncertainty in healthcare and other tabular datasets using generative models.

RIGA converts tabular data into image representations and uses generative models to create synthetic samples for underrepresented classes. The generated data can then be evaluated using image-based classifiers such as CNNs or transformed back into tabular form for models such as XGBoost.

## Related Publication

This repository supports the following peer-reviewed research paper:

**“Handling Uncertainty in Health Data Using Generative Algorithms”**

Mahdi Arab Loodaricheh, Neh Majmudar, Anita Raja, and Ansaf Salleb-Aouissi  
GenAI4Health Workshop at AAAI, 2025

- Paper: https://arxiv.org/abs/2503.03715
- OpenReview: https://openreview.net/forum?id=X5EMRXRPe6

## Repository Maintainer

**Mahdi Arab Loodaricheh**  
Ph.D. Student in Computer Science  
The Graduate Center, City University of New York

## Implemented Components

The `RIGA.ipynb` notebook contains code for:

- Stratified five-fold data splitting
- Tabular-to-image transformation using DeepInsight
- Conditional Generative Adversarial Networks (cGANs)
- Vector-Quantized Variational Autoencoders (VQ-VAEs)
- Vector-Quantized Generative Adversarial Networks (VQGANs)
- Synthetic minority-sample generation
- CNN and XGBoost classification
- Comparison with SMOTE, ADASYN, and CTGAN
- Evaluation using accuracy and area under the ROC curve

## Requirements

The notebook uses Python and Jupyter Notebook with libraries including:

- NumPy
- pandas
- SciPy
- scikit-learn
- TensorFlow and Keras
- TensorFlow Probability
- PyTorch
- XGBoost
- imbalanced-learn
- CTGAN
- Matplotlib

A basic environment can be prepared with:

```bash
pip install jupyter numpy pandas scipy scikit-learn matplotlib \
tensorflow tensorflow-probability torch xgboost imbalanced-learn ctgan
