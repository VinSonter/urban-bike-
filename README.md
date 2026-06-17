# Bike-Sharing Demand Forecasting with Bidirectional LSTM

Forecasting hourly bike rental demand for an urban bike-sharing system using a Bidirectional Long Short-Term Memory (LSTM) network, built on historical usage, weather, and calendar data.

## Overview

Bike-sharing systems need to keep the right number of bikes at the right stations at the right time, but demand swings constantly with weather, time of day, holidays, and season. This project treats demand forecasting as a time-series regression problem and uses a Bidirectional LSTM to predict the next hour's rental count from the previous 10 hours of data. Unlike a standard LSTM, the bidirectional architecture processes the sequence in both directions, which helps it pick up on patterns that a forward-only model can miss.

## Dataset

Source: [UCI Machine Learning Repository – Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

| Feature | Description |
|---|---|
| `timestamp` | Date and time of the record |
| `cnt` | Count of new bike shares (target variable) |
| `t1` | Real temperature (°C) |
| `t2` | "Feels like" temperature (°C) |
| `hum` | Humidity (%) |
| `wind_speed` | Wind speed (km/h) |
| `weather_code` | Categorical weather condition |
| `is_holiday` | 1 if holiday, 0 otherwise |
| `is_weekend` | 1 if weekend, 0 otherwise |
| `season` | 0 = Spring, 1 = Summer, 2 = Fall, 3 = Winter |

## Approach

### Exploratory Data Analysis
- Checked for missing values, duplicates, and the date range covered
- Correlation heatmap and pairplot across all numeric features
- Violin plots comparing demand across holidays, weekends, and seasons
- Time-based breakdowns: demand over time, by month, by hour, and by day of week
- Distribution of demand on holidays, broken out by season

### Preprocessing
- Indexed the dataset by timestamp
- Split chronologically into 90% train / 10% test (no shuffling, since order matters for time series)
- Scaled `cnt`, `t1`, `t2`, `hum`, and `wind_speed` with scikit-learn's `RobustScaler`, fit on train and applied to test
- Reshaped the data into overlapping 10-hour windows so each sample gives the model the last 10 hours of context to predict the next hour's count

### Model Architecture
- Bidirectional LSTM layer (128 units)
- Dropout (rate 0.2) to reduce overfitting
- Dense output layer (1 unit) for the final demand prediction
- Loss: Mean Squared Error · Optimizer: Adam
- Trained for 30 epochs, batch size 32, with a 10% validation split held out from the training data

## Evaluation

Model error is measured with MAE, MSE, and RMSE (scikit-learn), cross-checked with Keras's `MeanSquaredError` metric. As a sanity check, the notebook also walks through a single one-step-ahead prediction using the last 10 hours of the test set: the actual scaled value was -0.49449 against a predicted -0.40693, giving a sense of how close the model tracks real demand on a single example.

## Repository Structure

```
.
├── notebook.ipynb       # EDA, preprocessing, model training, and evaluation
├── store_sharing.csv    # dataset (or see Dataset section to download)
├── requirements.txt     # Python dependencies
└── README.md
```

(Rename `notebook.ipynb` above to match whatever the actual notebook file is called in this repo.)

## Setup & Usage

```bash
git clone https://github.com/VinSonter/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook
```

Then open the notebook and run the cells top to bottom.

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, TensorFlow/Keras

## Future Work

- Feed in real-time weather and traffic data so predictions can adapt as conditions change
- Try deeper or attention-based architectures to capture longer-range dependencies
- Validate the approach on bike-sharing data from other cities to check how well it generalizes
- Move from a notebook prototype toward a deployable forecasting service
- Run a sensitivity analysis to see which features drive demand swings the most

## Author

Vinayak Sonter — MS Data Science, University of Massachusetts Dartmouth
