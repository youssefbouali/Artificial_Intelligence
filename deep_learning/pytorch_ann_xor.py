# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.optim as optim

# =====================
# Static Random
# =====================
torch.manual_seed(42)

# =====================
# XOR Data
# =====================
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([[0],[1],[1],[0]], dtype=torch.float32)

# =====================
# Network Definition
# =====================
class XORNet(nn.Module):
    def __init__(self):
        super(XORNet, self).__init__()
        self.hidden = nn.Linear(2, 4)
        self.output = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.sigmoid(self.hidden(x))
        x = self.sigmoid(self.output(x))
        return x

model = XORNet()

# =====================
# Loss and Optimizer
# =====================
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# =====================
# Entrainement
# =====================
epochs = 5000
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 1000 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# =====================
# Test
# =====================
with torch.no_grad():
    predictions = model(X)
    binary_preds = (predictions > 0.5).int()
    y_true = y.int()

# =====================
# Precision
# =====================
TP = ((binary_preds == 1) & (y_true == 1)).sum().item()
FP = ((binary_preds == 1) & (y_true == 0)).sum().item()

precision = TP / (TP + FP + 1e-8)

print("\nResults on XOR data:")
print("Predictions:", predictions.squeeze().numpy())
print("Binary predictions:", binary_preds.squeeze().numpy())
print("True labels:", y_true.squeeze().numpy())
print(f"Precision: {precision:.4f}")


# Test with new data
new_inputs = torch.tensor([[0.2,0.8],[0.5,0.5],[0.9,0.1],[0.1,0.1],[0.7,0.3]], dtype=torch.float32)
predictions = model(new_inputs)
print("Predictions:")
print(predictions.detach().numpy())

print("1/0 Predictions:")
binary_predictions = (predictions > 0.5).int()
print(binary_predictions)