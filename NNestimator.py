import torch
import torch.nn as nn
import torch.optim as optim

class Net(nn.Module):
    """
    Fully-connected feedforward neural network.
    """
    def __init__(self, layer_sizes):
        super(Net, self).__init__()
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def apply_constraints(model, s):
    """
    Enforce structured sparsity and weight clipping on the model parameters.
    """
    with torch.no_grad():
        # Flatten all parameters into a single vector
        all_params_list = []
        for param in model.parameters():
            all_params_list.append(param.data.view(-1))
        all_params = torch.cat(all_params_list)

        # Count non-zero parameters
        nonzero_mask = (all_params.abs() > 1e-6)
        nonzero_count = nonzero_mask.sum().item()

        # Enforce sparsity
        if nonzero_count > s:
            sorted_vals, _ = torch.sort(all_params.abs())
            threshold = sorted_vals[-s]
            for param in model.parameters():
                mask = (param.data.abs() < threshold)
                param.data[mask] = 0.0

        # Clip weights
        for param in model.parameters():
            param.data.clamp_(-1, 1)


def train_model_with_early_stop(loader, model, num_epochs, early_stop, s_max, X_valid, Y_valid, device, optimizer=None):
    """
    Train the model with validation-based early stopping and structured sparsity.

    Args:
        loader (DataLoader): Mini-batch data loader for training.
        model (nn.Module): Neural network model.
        num_epochs (int): Maximum number of training epochs.
        early_stop (int): Number of consecutive epochs without validation improvement to trigger stopping.
        s_max (int): Maximum number of non-zero parameters allowed.
        X_valid (torch.Tensor): Validation features.
        Y_valid (torch.Tensor): Validation labels.
        device (torch.device): Device for computation.
        optimizer (torch.optim.Optimizer): Optimizer. Defaults to Adam.

    Returns:
        model (nn.Module): Best-performing model.
        best_valid_error (float): Lowest validation error achieved.
        best_epoch (int): Epoch index where the best validation score was obtained.
    """
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    best_valid_error = float('inf')
    best_model_state = None
    best_epoch = 0
    early_stopping_counter = 0

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            apply_constraints(model, s_max)  # Apply sparsity constraints after each parameter update
            epoch_loss += loss.item() * batch_x.size(0)
        epoch_loss /= len(loader.dataset)

        # Evaluate validation performance
        model.eval()
        with torch.no_grad():
            valid_outputs = model(X_valid)
            valid_error = criterion(valid_outputs, Y_valid)

        # Update best model if validation improves
        if valid_error.item() < best_valid_error:
            best_valid_error = valid_error.item()
            best_model_state = model.state_dict()
            best_epoch = epoch
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= early_stop:
                break

    # Restore best-performing model parameters
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, best_valid_error, best_epoch


def train_model_without_early_stop(loader, model, num_epochs, s_max, device, optimizer=None, early_stop_threshold=None):
    """
    Train the model with fixed num_epochs, sparsity and layer structure.
    """

    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            apply_constraints(model, s_max)
            epoch_loss += loss.item() * batch_x.size(0)
        epoch_loss /= len(loader.dataset)

        if early_stop_threshold and epoch_loss < early_stop_threshold:
            print(f"Loss threshold {early_stop_threshold:.6f}, stop at{epoch + 1}")
            break

    return model,optimizer