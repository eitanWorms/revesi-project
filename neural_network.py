import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
import json
import matplotlib.pyplot as plt

class TicTacToeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(27, 64)
        self.layer2 = nn.Linear(64, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        # Layer 1
        x = self.layer1(x)
        x = torch.relu(x)

        # Layer 2
        x = self.layer2(x)
        x = torch.relu(x)

        # Output layer
        x = self.output(x)
        x = torch.sigmoid(x)

        return x

# Training
def train(model, train_loader, test_loader, device, epochs=2000, learning_rate=0.001):
    loss_fn = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    train_loss_history = []
    test_loss_history = []

    print("\nStarting Training Loop...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_X, batch_Y in train_loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

            optimizer.zero_grad()
            # Forward pass
            y_pred = model(batch_X)
            # Calculate loss
            loss = loss_fn(y_pred, batch_Y)
            # Backward pass
            loss.backward()
            # Weight update
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_loss_history.append(avg_loss)

        if epoch % 50 == 0:
            avg_test_loss = evaluate(model, test_loader, device)
            test_loss_history.append(avg_test_loss)
            print(f"Epoch {epoch} | Average Training Loss: {avg_loss:.5f} | Average Test Loss: {avg_test_loss:.5f}")

    return train_loss_history, test_loss_history

# Evaluation
def evaluate(model, loader, device):
    model.eval()  # Set model to evaluation mode
    loss_fn = nn.MSELoss()
    total_loss = 0

    with torch.no_grad():  # Disable gradient calculation for efficiency
        for batch_X, batch_Y in loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            predictions = model(batch_X)
            loss = loss_fn(predictions, batch_Y)
            total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    model.train()  # Reset to training mode
    return avg_loss

# Load network weights from .pth file
import torch
import torch.nn as nn

# Must match ai_try_things.py exactly
class ReversiNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


def load_network(model_path, device):
    # First, peek at the saved input size so we don't hardcode it
    state = torch.load(model_path, map_location=device, weights_only=True)
    input_size = state['net.0.weight'].shape[1]
    print(f"Detected input size: {input_size}")

    model = ReversiNet(input_size=input_size)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict_score(model, board_state_int, device):
    # Reconstruct the same vector that load_data() in ai_try_things built:
    # key was str(board_state_int), each char divided by 9.0, padded to input_size
    input_size = next(model.parameters()).shape[1]
    key = str(board_state_int)
    vec = [int(c) / 9.0 for c in key]
    vec += [0.0] * (input_size - len(vec))

    x = torch.tensor([vec], dtype=torch.float32).to(device)
    with torch.no_grad():
        return model(x).item()

