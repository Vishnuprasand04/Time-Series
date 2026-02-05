# ============================================================
# Advanced Time Series Forecasting with Neural ODEs
# ============================================================

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.integrate import solve_ivp
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

from torchdiffeq import odeint

# ======================
# Global Configuration
# ======================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ======================
# 1. DATA GENERATION
# ======================
def lorenz_system(t, state, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return [dx, dy, dz]

def generate_lorenz_data(
    n_steps=3000,
    dt=0.01,
    initial_state=[1.0, 1.0, 1.0]
):
    t_span = (0, n_steps * dt)
    t_eval = np.linspace(*t_span, n_steps)

    sol = solve_ivp(
        lorenz_system,
        t_span,
        initial_state,
        t_eval=t_eval,
        method="RK45"
    )

    return sol.y.T  # shape: (N, 3)

data = generate_lorenz_data()
data = (data - data.mean(axis=0)) / data.std(axis=0)

# ======================
# 2. DATA PREPARATION
# ======================
def create_sequences(data, input_len=20, pred_len=10):
    X, Y = [], []
    for i in range(len(data) - input_len - pred_len):
        X.append(data[i:i+input_len])
        Y.append(data[i+input_len:i+input_len+pred_len])
    return np.array(X), np.array(Y)

INPUT_LEN = 20
PRED_LEN = 10

X, Y = create_sequences(data, INPUT_LEN, PRED_LEN)

split = int(0.8 * len(X))
X_train, Y_train = X[:split], Y[:split]
X_test, Y_test = X[split:], Y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
Y_train = torch.tensor(Y_train, dtype=torch.float32).to(DEVICE)
X_test = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
Y_test = torch.tensor(Y_test, dtype=torch.float32).to(DEVICE)

# ======================
# 3. NEURAL ODE MODEL
# ======================
class ODEFunc(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, hidden_dim)
        )

    def forward(self, t, x):
        return self.net(x)

class NeuralODEForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.odefunc = ODEFunc(hidden_dim)
        self.decoder = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, steps):
        batch_size = x.size(0)
        h = self.encoder(x[:, -1])

        t = torch.linspace(0, steps, steps).to(DEVICE)
        h_traj = odeint(self.odefunc, h, t)

        outputs = self.decoder(h_traj)
        return outputs.permute(1, 0, 2)

neural_ode = NeuralODEForecaster(3, 16, 3).to(DEVICE)

# ======================
# 4. BASELINE LSTM MODEL
# ======================
class LSTMForecaster(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim * PRED_LEN)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1]
        out = self.fc(out)
        return out.view(-1, PRED_LEN, 3)

lstm_model = LSTMForecaster(3, 64, 3).to(DEVICE)

# ======================
# 5. TRAINING FUNCTION
# ======================
def train_model(model, optimizer, epochs=20):
    loss_fn = nn.MSELoss()
    start = time.time()

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        if isinstance(model, NeuralODEForecaster):
            preds = model(X_train, PRED_LEN)
        else:
            preds = model(X_train)

        loss = loss_fn(preds, Y_train)
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.6f}")

    return time.time() - start

# ======================
# 6. TRAIN MODELS
# ======================
print("\nTraining Neural ODE...")
neural_ode_time = train_model(
    neural_ode,
    optim.Adam(neural_ode.parameters(), lr=0.001),
    epochs=25
)

print("\nTraining LSTM...")
lstm_time = train_model(
    lstm_model,
    optim.Adam(lstm_model.parameters(), lr=0.001),
    epochs=25
)

# ======================
# 7. EVALUATION
# ======================
def evaluate(model):
    model.eval()
    with torch.no_grad():
        if isinstance(model, NeuralODEForecaster):
            preds = model(X_test, PRED_LEN)
        else:
            preds = model(X_test)

    preds = preds.cpu().numpy().reshape(-1, 3)
    true = Y_test.cpu().numpy().reshape(-1, 3)

    mse = mean_squared_error(true, preds)
    mae = mean_absolute_error(true, preds)
    return mse, mae

neural_ode_mse, neural_ode_mae = evaluate(neural_ode)
lstm_mse, lstm_mae = evaluate(lstm_model)

# ======================
# 8. RESULTS
# ======================
print("\n========= RESULTS =========")
print("Neural ODE")
print(f"MSE: {neural_ode_mse:.6f}")
print(f"MAE: {neural_ode_mae:.6f}")
print(f"Training Time: {neural_ode_time:.2f}s")

print("\nLSTM Baseline")
print(f"MSE: {lstm_mse:.6f}")
print(f"MAE: {lstm_mae:.6f}")
print(f"Training Time: {lstm_time:.2f}s")

# ======================
# 9. VISUALIZATION
# ======================
plt.figure(figsize=(10, 5))
plt.plot(true[:500, 0], label="True")
plt.plot(preds[:500, 0], label="Predicted")
plt.title("Forecast Comparison (X-dimension)")
plt.legend()
plt.show()
