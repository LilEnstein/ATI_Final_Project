Predictive Maintenance for Industrial Pumps using LSTM
📌 Project Overview

This project implements a Predictive Maintenance system for industrial pumps using a Recurrent Neural Network (RNN) with LSTM architecture.
The model analyzes multivariate time-series sensor data to predict the operational state of a pump and detect rare failure events in advance.

The goal is to:

Learn temporal patterns from sensor signals

Handle extreme class imbalance (very few failure cases)

Accurately classify pump states:

NORMAL

RECOVERING

BROKEN

This project was developed as part of an academic course on Artificial Intelligence / Deep Learning.

🧠 Dataset Description

Source: Industrial pump sensor dataset (CSV format)

Total samples: 220,320

Features:

51 continuous sensor readings (sensor_00 → sensor_51)

Target variable: machine_status

Class Distribution (Highly Imbalanced)
Class	Samples
NORMAL	205,836
RECOVERING	14,477
BROKEN	7

⚠️ The extreme rarity of the BROKEN class makes this a challenging real-world predictive maintenance problem.

🔧 Project Workflow
1. Data Cleaning & Preparation

Removed non-informative columns (timestamp, index columns, empty sensors)

Handled missing values using forward fill + backward fill

Verified data consistency and label distribution

2. Encoding & Scaling

Encoded labels using LabelEncoder

Standardized sensor features using StandardScaler

Saved the scaler for later inference

3. Time-Series Windowing

Converted raw sensor data into sliding windows

Window size: 10 time steps

Input shape: (samples, 10, 51)

4. Train / Test Split

Time-aware split (no shuffling):

80% training

20% testing

5. Handling Class Imbalance

Applied oversampling for rare failure cases

Used class weights during training to penalize misclassification of minority classes

🏗️ Model Architecture

The model is a stacked LSTM network built with TensorFlow / Keras.

Input (10 × 51)
↓
LSTM (64 units, return_sequences=True)
↓
Dropout (0.2)
↓
LSTM (32 units)
↓
Dropout (0.2)
↓
Dense (Softmax, 3 classes)


Training configuration:

Loss function: categorical_crossentropy

Optimizer: Adam (with gradient clipping)

Batch size: 64

Epochs: 5

Validation split: 10%

📊 Results & Evaluation
Test Set (Last 20% of data)

Accuracy: ~99%

No BROKEN samples present (realistic scenario)

Full Dataset Evaluation

BROKEN recall: 100% (7/7 detected)

Overall accuracy: ~100%

This confirms that the model successfully learned rare failure patterns from historical data.

🔍 Inference & Usage

The notebook includes a reusable inference function:

predict_pump_status(input_window, model, scaler)


Input:

A window of sensor data with shape (10, 51)

Output:

Predicted pump status (NORMAL, RECOVERING, BROKEN)

Prediction confidence

A demo inference is included at the end of the notebook.

📁 Repository Structure
├── 62FIT4ATI_Group 17_Topic 2.ipynb   # Main notebook
├── sensor.csv                        # Dataset (not included if large)
├── scaler.pkl                        # Saved StandardScaler
├── final_pump_model.keras            # Trained LSTM model
└── README.md                         # Project documentation

🚀 Technologies Used

Python

Pandas, NumPy

Scikit-learn

TensorFlow / Keras

Matplotlib, Seaborn

📌 Notes

The project focuses on time-series learning, not random sampling.

Class imbalance is treated as a core design challenge, not ignored.

The approach reflects real-world industrial predictive maintenance constraints.

👤 Author

Group 17 – Topic 2
Faculty of Information Technology
Academic Year: 2024–2025