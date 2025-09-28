# Video Game Sales Prediction

A machine learning project to predict video game sales categories using the Kaggle Video Game Sales 2024 dataset.

## Project Structure

```
video-game-sales-prediction/
│
├── data/
│   └── video_game_sales_2024.csv   # dataset
│
├── notebooks/
│   └── 01_EDA_and_Modeling.ipynb   # main notebook
│
├── src/
│   ├── preprocess.py                # data cleaning functions
│   ├── eda.py                       # visualization functions
│   ├── model.py                     # ML training & evaluation
│   └── utils.py                     # helper functions
│
├── app/
│   └── dashboard.py                 # simple Streamlit app
│
├── requirements.txt
└── README.md
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the main notebook:
```bash
jupyter notebook notebooks/01_EDA_and_Modeling.ipynb
```

3. Launch the Streamlit dashboard:
```bash
streamlit run app/dashboard.py
```

## Features

- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Multiple ML models (Logistic Regression, Random Forest)
- Model evaluation and feature importance analysis
- Interactive Streamlit dashboard

## Target Variable

The project creates a categorical target variable `sales_category` with three levels:
- **High**: Top 25% of sales
- **Medium**: Middle 50% of sales  
- **Low**: Bottom 25% of sales

