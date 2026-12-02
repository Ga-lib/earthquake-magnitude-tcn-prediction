# Seismic Earthquake Forecasting in Bangladesh - Magnitude Prediction [Deep Learning ]

## earthquake-magnitude-tcn-prediction
A deep learning system for predicting earthquake magnitudes (Richter scale) using Temporal Convolutional Networks (TCN). This project processes historical seismic time-series data to forecast event intensity. Built with TensorFlow/Keras.


Advanced Model Architecture: Uses a Temporal Convolutional Network (TCN) with residual connections (Add layers), which is superior to standard RNNs for long-term dependencies in seismic data.

Complex Feature Engineering: Implements a comprehensive preprocessing pipeline using ColumnTransformer to handle both numerical scaling (latitude, depth, distance) and categorical encoding (country, area).

Time-Series Sequencing: Utilizes a 20-step lookback window to create sequential training data, allowing the model to "remember" the pattern of previous seismic events before predicting the next one.

State-of-the-Art Tools: Built using TensorFlow 2.x, Scikit-Learn, and Pandas, optimized for GPU acceleration on Google Colab.

## 📊 Results (from the notebook)

| Model | MAE | RMSE |
|---|---|---|
| Temporal Convolutional Network (dilated causal Conv1D) | **0.8502** | **0.9412** |

Errors are in Richter magnitude units on the test set.


## ▶️ Run it yourself

```bash
git clone https://github.com/Ga-lib/earthquake-magnitude-tcn-prediction.git
cd earthquake-magnitude-tcn-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scriptsctivate
pip install -r requirements.txt
jupyter notebook earthquake-magnitude-tcn-prediction.ipynb
```

The notebook was written in Google Colab: cells that mount Google Drive (`from google.colab import drive`) can be skipped locally, and the dataset path in the loading cell should point to your local copy.
