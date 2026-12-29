# E-Commerce Customer Intelligence (K-Means & SVM)

An end-to-end Machine Learning project combining **Unsupervised Learning (K-Means)** for Customer Segmentation and **Supervised Learning (SVM)** for Customer Churn Prediction.

## Project Overview
1. **Customer Segmentation (K-Means):** Discovers hidden behavioral customer groups based on age, income, spending score, purchase frequency, average order value, and website visits.
2. **Customer Churn Prediction (SVM):** Predicts customers at risk of churning using demographic, behavioral, and subscription features with an RBF/Linear SVM pipeline.

## Repository Structure
```text
├── data/
│   ├── kmeans_customer_segmentation.csv
│   └── svm_customer_churn.csv
├── notebooks/
│   ├── 1_kmeans.ipynb
│   └── 2_svm.ipynb
├── src/
│   ├── segmentation_pipeline.py
│   └── churn_pipeline.py
├── images/
├── requirements.txt
└── README.md