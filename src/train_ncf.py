import torch
import torch.optim as optim
import torch.nn as nn

def train_ncf(model, train_loader, val_loader, epochs=10, lr=0.001, device=None, weight_decay=1e-5):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # Koristimo reduction='sum' da bismo mogli tačno računati MSE preko celog skupa
    criterion = nn.MSELoss(reduction='sum')

    best_val_rmse = float('inf')
    for epoch in range(1, epochs+1):
        model.train()
        total_train_loss = 0.0
        train_count = 0
        for batch in train_loader:
            user = batch['user'].to(device)
            movie = batch['movie'].to(device)
            rating = batch['rating'].to(device)

            optimizer.zero_grad()
            preds = model(user, movie).float()
            # Ukoliko model vraća dim (batch,), OK. Ako (batch,1), uraditi preds = preds.squeeze()
            # Opcionalno ogranicenje predikcije: preds = torch.clamp(preds, 1.0, 5.0)
            loss = criterion(preds, rating)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            train_count += user.size(0)

        train_mse = total_train_loss / train_count
        train_rmse = train_mse ** 0.5

        # VALIDATION
        model.eval()
        total_val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                user = batch['user'].to(device)
                movie = batch['movie'].to(device)
                rating = batch['rating'].to(device)
                preds = model(user, movie).float()
                vloss = criterion(preds, rating)
                total_val_loss += vloss.item()
                val_count += user.size(0)

        val_mse = total_val_loss / val_count
        val_rmse = val_mse ** 0.5

        # checkpoint najbolji model
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(model.state_dict(), "best_model.pth")

        print(f"Epoch {epoch}/{epochs}  Train RMSE: {train_rmse:.4f}  Val RMSE: {val_rmse:.4f}")
