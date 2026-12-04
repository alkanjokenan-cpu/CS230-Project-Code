"""
The five models compared in the report (Methods section and hyperparameter table):

    majority   always predicts the most common class in the training set
    logreg     logistic regression on the 8 window features, balanced class weights
    mlp        MLP (hidden layers of 16 and 8 ReLU units) on the 8 window features
    cnn        1-D convolutional network on the raw z-scored heart-rate window
    lstm       LSTM on the raw z-scored heart-rate window

`fit_predict` trains any of them and returns its test predictions and its
accuracy on the training windows.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = ["majority", "logreg", "mlp", "cnn", "lstm"]
torch.set_num_threads(1)        # fastest for these tiny networks, and reproducible


class CNN1D(nn.Module):
    """Two convolutions (16 and 32 filters, kernel 3), each with batch norm and
    ReLU; mean- and max-pooling over time; dropout; linear layer (1,923 parameters)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 3))

    def forward(self, x):                           # x: (batch, L)
        h = self.conv(x.unsqueeze(1))               # (batch, 32, L)
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


class LSTMNet(nn.Module):
    """One LSTM layer (16 hidden units) read out from its last hidden state;
    dropout; linear layer (1,267 parameters)."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=16, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(16, 3))

    def forward(self, x):                           # x: (batch, L)
        _, (h, _) = self.lstm(x.unsqueeze(-1))      # h: (1, batch, 16)
        return self.head(h[-1])


def train_net(name, X, y, rec, seed):
    """Train the CNN or LSTM with Adam (learning rate 1e-3, weight decay 1e-4) on
    cross-entropy, in batches of 32, for up to 300 epochs. Early stopping: ~15% of
    the training recordings are held out, and we keep the weights from the epoch
    with the lowest loss on them (patience 30). Returns the network and a mask of
    the windows it was fitted on."""
    recs = np.array(sorted(set(rec)))
    n_held = min(len(recs) - 1, max(1, round(0.15 * len(recs))))
    held = np.isin(rec, np.random.default_rng(10_000 + seed).choice(recs, n_held, replace=False))

    torch.manual_seed(seed)
    batches = np.random.default_rng(seed)
    net = CNN1D() if name == "cnn" else LSTMNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    X_fit, y_fit = torch.tensor(X[~held]), torch.tensor(y[~held])
    X_held, y_held = torch.tensor(X[held]), torch.tensor(y[held])

    best_loss, best_state, bad_epochs = np.inf, None, 0
    for epoch in range(300):
        net.train()
        order = batches.permutation(len(y_fit))
        for i in range(0, len(order), 32):
            idx = torch.from_numpy(order[i:i + 32])
            if len(idx) < 2:                        # batch norm needs 2+ samples
                continue
            opt.zero_grad()
            loss_fn(net(X_fit[idx]), y_fit[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            held_loss = loss_fn(net(X_held), y_held).item()
        if held_loss < best_loss - 1e-4:
            best_loss, bad_epochs = held_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= 30:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, ~held


def predict(net, X):
    with torch.no_grad():
        return net(torch.tensor(X)).argmax(dim=1).numpy()


def fit_predict(name, data, train, test, seed):
    """Train model `name` on the windows selected by boolean mask `train` and
    predict the windows selected by `test`. Returns (predictions, training accuracy)."""
    X, F, y, rec = data["X"], data["F"], data["y"], data["rec"]
    if name == "majority":
        top = np.bincount(y[train], minlength=3).argmax()
        return np.full(test.sum(), top), np.mean(y[train] == top)
    if name in ("logreg", "mlp"):
        clf = (LogisticRegression(max_iter=2000, class_weight="balanced")
               if name == "logreg" else
               MLPClassifier(hidden_layer_sizes=(16, 8), alpha=1e-3, max_iter=3000,
                             random_state=seed))
        model = make_pipeline(StandardScaler(), clf).fit(F[train], y[train])
        return model.predict(F[test]), model.score(F[train], y[train])
    net, fitted = train_net(name, X[train], y[train], rec[train], seed)
    train_acc = np.mean(predict(net, X[train][fitted]) == y[train][fitted])
    return predict(net, X[test]), train_acc
