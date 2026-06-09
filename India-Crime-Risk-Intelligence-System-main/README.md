Crime Prediction & Analysis Dashboard

Overview
This project is an interactive Crime Data Analysis and Prediction Dashboard built using Python, Streamlit, and Machine Learning. The dashboard visualizes historical crime patterns, highlights geographic hotspots, forecasts future crime trends, and provides an AI-powered chatbot for insights.
The goal is to help users understand crime distribution across regions and explore predictive analytics in an intuitive interface.

Features:

1. Interactive Crime Dashboard
Visualizes crime statistics across states
Dynamic charts and filters
Allows users to explore crime trends over time

2. Crime Hotspot Heatmap
Displays crime density using a glowing heatmap visualization
Helps identify high-crime regions quickly

3. Crime Forecasting
Uses a Random Forest Machine Learning model to predict future crime trends
Forecast map highlights predicted high-risk regions

4. AI Crime Insight Chatbot
Built using Ollama + Phi3 model
Users can ask questions about crime data
Generates explanations and insights from the dataset

5. Interactive Visualizations
Heatmaps
Time trend charts
Geographic crime distribution maps

Technologies Used:

Programming Language - Python
Frameworks & Libraries-
Streamlit
Pandas
NumPy
Plotly
Scikit-learn

Machine Learning Model - Random Forest Regressor
AI Chatbot- Ollama:Phi3:mini Model


Machine Learning Approach:
The project uses a Random Forest Regressor for crime prediction.

Reasons for choosing Random Forest:
Handles complex relationships between features
Reduces overfitting by combining multiple decision trees
Performs well on structured datasets
Requires minimal preprocessing
The model uses historical crime data to forecast potential crime trends in future periods.

Project Structure:
crime-dashboard/
│
├── app.py                # Main Streamlit dashboard
├── data/                 # Crime datasets
├── geojson/              # Geographic boundary files
├── models/               # Trained ML models
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
