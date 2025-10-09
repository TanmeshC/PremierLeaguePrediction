# Premier League Table Prediction using ML & Time Series

Welcome to the land where football meets machine learning — because who needs “gut feelings” when you have XGBoost?  
This project predicts Premier League standings using historical data, team stats, and a pinch of math magic.  
(Yes, even Manchester United can’t escape the data’s judgment.)

---

## Overview

This project uses multiple machine learning models and time series analysis to predict the final league positions of football clubs based on their performance stats.  
Promoted teams? Don’t worry — we gave them a proper welcome to the dataset too.

---

## Features

- Predicts Premier League table standings  
- Uses real historical data (seasonal team stats)  
- Handles promoted clubs intelligently using multi-season data  
- Compares predictions across multiple ML models  
- Saves results automatically in an Excel sheet  

---

## Machine Learning Models Used

| Model | Purpose |
|--------|----------|
| XGBoost | Main model for ranking predictions |
| Random Forest | For ensemble comparison |
| Linear Regression | For baseline and interpretability |
| K-Means | Clustering performance patterns |
| ARIMA | Time series prediction for form trends |

---

## Tech Stack

- Python 3.10+  
- Libraries: pandas, numpy, xgboost, scikit-learn, matplotlib, statsmodels  
- Environment: Jupyter Notebook (.ipynb)  
- Output: Excel (.xlsx) leaderboard of predicted standings  

---

## Project Structure

