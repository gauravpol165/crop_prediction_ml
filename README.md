# 🌱 Crop Prediction ML

A machine learning web application that recommends a suitable crop based on soil and environmental conditions.

## 🚀 Features

* Predicts from **N, P, K, temperature, humidity, pH and rainfall**
* Compares multiple ML models
* Random Forest selected as the final model
* Input range validation
* Prediction probability
* Crop image with prediction
* Flask web interface

## 🤖 Machine Learning

**Problem:** Multiclass Classification

**Dataset:** 2,200 samples, 22 crop classes

**Models Compared:**

| Model             |   Accuracy |
| ----------------- | ---------: |
| KNN               |     95.68% |
| Decision Tree     |     98.64% |
| **Random Forest** | **99.55%** |

The final Random Forest was further evaluated using 5-fold cross-validation and hyperparameter tuning.

## 🛠️ Tech Stack

**Python · Pandas · NumPy · Scikit-learn · Matplotlib · Flask · HTML · CSS · Joblib**

## 📁 Project Structure

```text
crop_prediction/
├── front/
│   ├── app.py
│   ├── model_improved.pkl
│   ├── Crop_recommendation.csv
│   ├── templates/
│   └── static/
│       └── crops/
├── notebooks/
│   └── EDA.ipynb
└── README.md
```

## ▶️ Run Locally

```bash
git clone https://github.com/gauravpol165/crop_prediction_ml.git
cd crop_prediction_ml/front
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## 👨‍💻 Author

**Gaurav Pol**

GitHub: https://github.com/gauravpol165
