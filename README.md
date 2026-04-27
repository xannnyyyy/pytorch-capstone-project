PyTorch Implementation for Regression and Classification Tasks

This project demonstrates the implementation of regression and classification models using PyTorch.

Project Structure:

regression_task/
- house_price_prediction.py
- housing.csv

classification_task/
- iris_classification.py


Regression Task:

Dataset:
Boston Housing Dataset

Preprocessing Steps:
- Loaded dataset using pandas
- Split dataset into features and target variable
- Applied train-test split
- Performed feature scaling using StandardScaler
- Converted data into PyTorch tensors

Model Architecture:
Input layer → 64 neurons
Hidden layer → 32 neurons
Output layer → 1 neuron

Loss Function:
Mean Squared Error (MSE)

Optimizer:
Adam optimizer

Evaluation Metrics:
MSE
RMSE
R2 Score


Classification Task:

Dataset:
Iris Dataset

Preprocessing Steps:
- Loaded dataset using sklearn
- Applied train-test split
- Performed feature scaling
- Converted data into tensors

Model Architecture:
Input layer → 16 neurons
Hidden layer → 8 neurons
Output layer → 3 neurons

Loss Function:
CrossEntropyLoss

Optimizer:
Adam optimizer

Evaluation Metrics:
Accuracy
Confusion Matrix


How to Run the Project:

Install required libraries:

pip install torch pandas numpy scikit-learn

Run regression model:

python regression_task/house_price_prediction.py

Run classification model:

python classification_task/iris_classification.py
