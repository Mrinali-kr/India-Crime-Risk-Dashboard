# Crime Prediction & Analysis Dashboard

## Overview

The Crime Prediction & Analysis Dashboard is an interactive crime intelligence platform built using Python, Streamlit, and Machine Learning. The system enables users to analyze historical crime data, identify crime hotspots, forecast future crime trends, perform face recognition-based suspect identification, and interact with an AI-powered chatbot for crime-related insights.

The objective of this project is to provide a comprehensive crime analysis solution that combines data visualization, predictive analytics, artificial intelligence, and computer vision to support informed decision-making.

---

## Key Features

### Interactive Crime Dashboard

* Visualizes crime statistics across states and regions
* Dynamic charts and filtering options
* Analysis of crime trends over time
* User-friendly Streamlit interface

### Crime Hotspot Detection

* Interactive heatmaps showing crime density
* Geographic visualization of high-risk regions
* Quick identification of crime-prone areas

### Crime Forecasting

* Machine Learning-based crime prediction
* Random Forest Regressor model
* Forecasts future crime trends using historical data
* Highlights potential high-risk locations

### Face Recognition System

* Upload and analyze facial images
* Match faces against a stored facial database
* Assist in suspect identification and verification

### AI Crime Insight Chatbot

* Powered by Ollama and Phi-3 Mini
* Provides insights based on available crime data

### Interactive Visualizations

* Heatmaps
* Geographic crime distribution maps
* Predictive risk visualizations

---

## Technologies Used

### Programming Language

* Python

### Frameworks & Libraries

* Streamlit
* Pandas
* NumPy
* Plotly
* Scikit-learn
* OpenCV
* Face Recognition

### Machine Learning

* Random Forest Regressor

### Artificial Intelligence

* Ollama
* Phi-3 Mini

---

## Machine Learning Approach

The project uses a Random Forest Regressor for crime prediction.

### Why Random Forest?

* Handles complex relationships between variables
* Reduces overfitting through ensemble learning
* Performs effectively on structured datasets
* Requires minimal preprocessing
* Provides reliable predictive performance

The model analyzes historical crime records to forecast future crime patterns and identify potentially high-risk areas.

---

## Project Structure

```text
India-Crime-Risk-Intelligence-System/

├── app.py                  # Main Streamlit application
├── model.py                # Machine learning model
├── data/                   # Crime datasets
├── .streamlit/             # Streamlit configuration
├── faces_db.pkl            # Face recognition database
├── README.md               # Project documentation
└── requirements.txt        # Project dependencies
```

---

## Future Enhancements

* Real-time crime data integration
* Advanced facial recognition capabilities
* Crime clustering and anomaly detection
* Multi-city crime intelligence support
* Mobile application deployment
* Enhanced AI investigation assistant

---

Crime Risk Intelligence System using Machine Learning, Artificial Intelligence, Data Visualization, and Computer Vision.
