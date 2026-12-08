# 🏠 Azure Housing Price Prediction

A machine learning web application that predicts housing prices using Linear Regression, deployed on Microsoft Azure.

## 🌐 Live Demo
[Housing Price Prediction App](https://housing-price-app.graysky-e59160e4.westus2.azurecontainerapps.io)

## 📋 Project Overview

This project demonstrates an end-to-end ML deployment pipeline on Azure:
- Data exploration and model training in **Azure Machine Learning Studio**
- Interactive web app built with **Streamlit**
- Containerized with **Docker**
- Hosted on **Azure Container Registry (ACR)** and **Azure Container Apps**

## 🗂️ Project Structure

```
├── app/
│   ├── app.py                  # Streamlit web application
│   ├── preprocessing.py        # Custom sklearn transformer
│   ├── Dockerfile              # Docker container config
│   ├── requirements.txt        # Python dependencies
│   ├── Housing.csv             # Dataset
│   └── models/
│       ├── housing_price_model.pkl   # Trained model
│       └── model_metrics.json        # Model evaluation metrics
├── data/
│   └── Housing.csv             # Original dataset
├── models/
│   ├── housing_price_model.pkl
│   └── model_metrics.json
└── notebook/
    └── Housing_Price_Prediction_Demo.ipynb
```

## 🤖 Model Details

| Property | Value |
|----------|-------|
| Algorithm | Linear Regression |
| Framework | scikit-learn 1.5.1 |
| R² Score (Test) | 0.6495 |
| R² Score (Train) | 0.6854 |
| CV R² Mean | 0.6469 ± 0.0364 |

## 📊 Dataset

- **Source:** Housing.csv
- **Rows:** 545
- **Features:** 13 (area, bedrooms, bathrooms, stories, parking, and binary features)
- **Target:** Price (INR)

## 🚀 Deployment Architecture

```
Azure ML Studio (Training)
        ↓
Docker Image
        ↓
Azure Container Registry (housingpriceacr)
        ↓
Azure Container Apps (housing-price-app)
        ↓
Live Web App
```

## 🛠️ Tech Stack

- **ML:** scikit-learn, pandas, numpy
- **App:** Streamlit
- **Container:** Docker
- **Cloud:** Azure ML, Azure ACR, Azure Container Apps
- **Language:** Python 3.10

## 📱 App Pages

1. **🏠 Home Dashboard** - Overview and key stats
2. **📊 Data Exploration** - Dataset analysis and visualizations
3. **📈 Model Performance** - Evaluation metrics and charts
4. **🔮 Predict Price** - Interactive price prediction tool
5. **ℹ️ About the Model** - Model details and architecture

## 🏃 Run Locally

```bash
git clone https://github.com/AnantVerma-2022/azure-house-price-prediction-deployment.git
cd azure-house-price-prediction-deployment
pip install -r app/requirements.txt
streamlit run app/app.py
```

## 🐳 Run with Docker

```bash
docker build -t housing-price-app ./app
docker run -p 8501:8501 housing-price-app
```

Then open: http://localhost:8501
