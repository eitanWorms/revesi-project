import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
import json
import matplotlib.pyplot as plt

operation_mode = "TRAIN"

DATA_PATH = r"C:\Users\eitan\PycharmProjects\final_reversi_project\boards_for_revesi_hueristic_for_model.json"
MODEL_PATH = "reversi_model_work.pth"
BATCH_SIZE = 128
EPOCHS = 400
LR = 0.001


# ==========================
# DATA LOADER
# ==========================
def load_and_encode_data(file_path):
    print(f"Reading data from {file_path}...")
    with open(file_path, 'r') as f:
        raw_data = json.load(f)

    X_list = []
    Y_list = []
    #חלוקה ל X ו Y
    for key, values in raw_data.items():
        board_vector = encode_single_board(key)
        X_list.append(board_vector)
        Y_list.append([values[0]])

    X = torch.tensor(X_list, dtype=torch.float32)
    Y = torch.tensor(Y_list, dtype=torch.float32)

    print(f"Final X shape: {X.shape}")  # should be (N, 192)
    return X, Y


# ==========================
# MODEL
# ==========================
class ReversiNet(nn.Module):
    def __init__(self, input_size=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1),

        )

    def forward(self, x):
        return self.net(x)


# ==========================
# TRAINING
# ==========================
def train(model, train_loader, test_loader, device):
    loss_fn = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    train_loss_history = []
    test_loss_history = []
    # variabels for early stopping
    best_test_loss = float("inf")
    patience = 25
    epochs_no_improve = 0
    best_epoch = 0

    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 5))

    print("\nStarting Training Loop...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch_X, batch_Y in train_loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)

            optimizer.zero_grad()
            y_pred = model(batch_X)
            loss = loss_fn(y_pred, batch_Y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)
        avg_test_loss = evaluate(model, test_loader, device)

        train_loss_history.append(avg_train_loss)
        test_loss_history.append(avg_test_loss)

        # early stopping
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), MODEL_PATH)  # save best checkpoint
            print(f"Epoch {epoch} | Train: {avg_train_loss:.5f} | Test: {avg_test_loss:.5f}  <- best saved")
        else:
            epochs_no_improve += 1
            print(f"Epoch {epoch} | Train: {avg_train_loss:.5f} | Test: {avg_test_loss:.5f}  (no improve {epochs_no_improve}/{patience})")
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping at epoch {epoch}. Best was epoch {best_epoch} with test loss {best_test_loss:.5f}")
                break

        # live plot
        ax.clear()
        ax.plot(train_loss_history, label="Train loss")
        ax.plot(test_loss_history, label="Test loss")
        ax.axvline(x=best_epoch, color='green', linestyle='--', label=f"Best epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training vs Test Loss (epoch {epoch})")
        ax.legend()
        plt.tight_layout()
        plt.pause(0.01)

    plt.ioff()
    plt.savefig("loss_curve.png")
    plt.show()

    return train_loss_history, test_loss_history


# ==========================
# EVALUATION
# ==========================
def evaluate(model, loader, device):
    model.eval()
    loss_fn = nn.MSELoss()
    total_loss = 0

    with torch.no_grad():
        for batch_X, batch_Y in loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            predictions = model(batch_X)
            loss = loss_fn(predictions, batch_Y)
            total_loss += loss.item()

    model.train()
    return total_loss / len(loader)


# ==========================
# ENCODE BOARD
# ==========================
def encode_single_board(base3_int_str):

    digits = []
    n = int(base3_int_str)
    for _ in range(64):
        digits.append(n % 3)
        n //= 3

    board_vector = []
    for d in digits:
        one_hot = [0.0, 0.0, 0.0]
        one_hot[d] = 1.0
        board_vector.extend(one_hot)

    return board_vector  # length 192


# ==========================
# LOAD NETWORK
# ==========================
def load_network(model_path, device):
    print(f"Loading model from {model_path}...")
    model = ReversiNet(input_size=192).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


# ==========================
# PREDICT
# ==========================
def predict_score(model, board_state_int, device):
    """
    Takes the base3 integer returned by board_to_base3(),
    encodes it, and returns the predicted score.
    """
    board_vector = encode_single_board(str(board_state_int))
    x_tensor = torch.tensor([board_vector], dtype=torch.float32).to(device)
    with torch.no_grad():
        prediction = model(x_tensor)
    return prediction.item()


# ==========================
# MAIN
# ==========================
if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if operation_mode == "TRAIN":
        X, Y = load_and_encode_data(DATA_PATH)

        dataset = TensorDataset(X, Y)
        train_size = int(0.8 * len(dataset))
        test_size = len(dataset) - train_size

        generator = torch.Generator()
        generator.manual_seed(42)

        train_ds, test_ds = random_split(dataset, [train_size, test_size], generator=generator)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

        model = ReversiNet(input_size=192).to(device)
        print(f"Input size: 192")

        train(model, train_loader, test_loader, device)
        print("Done. Best model saved to", MODEL_PATH)

    elif operation_mode == "INFERENCE":
        model = load_network(MODEL_PATH, device)
        # example: pass any base3 integer from board_to_base3()
        test_board_int = 123456789
        score = predict_score(model, test_board_int, device)
        print(f"Board {test_board_int} -> predicted score: {score:.4f}")