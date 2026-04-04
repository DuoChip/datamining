# Amazon Order Risk Analysis

## 🎯 Mục tiêu
Dự báo rủi ro hủy đơn/hoàn hàng để tối ưu hóa chi phí vận hành.

## 🛠 Thuật toán sử dụng
- **Baseline:** Decision Tree (Kỹ thuật môn học)
- **Advanced:** XGBoost (Công nghệ mới)


# Amazon Order Failure Risk Prediction and Operational Cost Optimization

## 1. Project Overview

This project implements a **data mining pipeline** for predicting risky e-commerce orders using the **Amazon Sales Dataset**.  
The main goal is to identify orders with a high probability of being **Cancelled** or **Returned**, then use the prediction results to support **operational decision-making** and **cost optimization**.

The project is developed in **Python** using **Jupyter Notebook (.ipynb)** inside **VSCode**.

Main models used:
- **Decision Tree**
- **XGBoost**

Main outputs:
- Exploratory Data Analysis (EDA) figures for report
- Cleaned and split datasets
- Model evaluation results
- Prediction outputs for dashboard/Tableau
- Feature importance analysis

---

## 2. Project Structure

```text
project/
│
├── data/
│   ├── raw/
│   │   └── AmazonSale.csv
│   ├── interim/
│   │   ├── train_raw.csv
│   │   ├── valid_raw.csv
│   │   └── test_raw.csv
│   └── processed/
│       ├── schema_report.csv
│       ├── missing_report.csv
│       ├── eda_tables/
│       ├── metrics/
│       ├── predictions/
│       └── feature_importance/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing_split.ipynb
│   └── 03_training_evaluation.ipynb
│
├── results/
│   ├── figures/
│   │   ├── eda/
│   │   └── models/
│   └── tableau/
│
├── report/
│   ├── main.tex
│   └── sections/
│       ├── 03_dataset_eda.tex
│       └── ch03/
│           ├── 03_1_source_context.tex
│           ├── 03_2_attribute_description.tex
│           ├── 03_3_problem_formulation.tex
│           └── 03_4_eda.tex
│
└── README.md