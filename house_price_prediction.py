import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score


# Load dataset
data = pd.read_csv("housing.csv")


# Features and target
X = data.drop("medv", axis=1).values
y = data["medv"].values.reshape(-1, 1)


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Convert to tensors
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)

y_train = torch.FloatTensor(y_train)
y_test = torch.FloatTensor(y_test)


# Model definition
model = nn.Sequential(
    nn.Linear(X.shape[1], 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)


# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)


# Training loop
epochs = 200

for epoch in range(epochs):

    predictions = model(X_train)

    loss = criterion(predictions, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")


# Testing
model.eval()

with torch.no_grad():
    test_predictions = model(X_test)


test_predictions = test_predictions.numpy()


# Evaluation metrics
mse = mean_squared_error(y_test, test_predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, test_predictions)


print("\nModel Evaluation Results")

print("MSE:", mse)

print("RMSE:", rmse)

print("R2 Score:", r2)