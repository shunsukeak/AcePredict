import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from collections import defaultdict

# ==== 1. Load Data ====
print("Loading data...")
df22 = pd.read_csv("/proj/vondrick/sa4469/prediction/atp_matches_2022.csv")
df23 = pd.read_csv("/proj/vondrick/sa4469/prediction/atp_matches_2023.csv")
df24 = pd.read_csv("/proj/vondrick/sa4469/prediction/atp_matches_2024.csv")
df = pd.concat([df22, df23, df24], ignore_index=True)

# Sort by date
df['tourney_date'] = pd.to_datetime(df['tourney_date'], format='%Y%m%d', errors='coerce')
df = df.sort_values('tourney_date').reset_index(drop=True)

# ==== 2. Load ELO Ratings from CSV ====
def load_elo_ratings_from_csv(csv_path):
    """Load ELO ratings from CSV file"""
    print(f"Loading ELO ratings from {csv_path}...")
    try:
        elo_df = pd.read_csv(csv_path)
        elo_ratings = {}
        
        # Assuming CSV has columns: Player, Elo (or similar)
        # Adjust column names based on your CSV structure
        if 'Player' in elo_df.columns and 'Elo' in elo_df.columns:
            for _, row in elo_df.iterrows():
                player = row['Player']
                elo = row['Elo']
                if pd.notna(player) and pd.notna(elo):
                    elo_ratings[player] = float(elo)
        
        print(f"Successfully loaded ELO ratings for {len(elo_ratings)} players")
        return elo_ratings
    except Exception as e:
        print(f"Warning: Could not load ELO ratings from CSV: {e}")
        return {}

# Load ELO ratings from your CSV file
elo_csv_path = "./elo.csv"
current_elo_ratings = load_elo_ratings_from_csv(elo_csv_path)

# ==== 3. Feature Engineering Functions ====

def compute_player_stats(df, lookback_matches=20):
    """Compute rolling statistics for each player"""
    player_stats = defaultdict(lambda: {
        'matches': [],
        'surface_stats': defaultdict(lambda: {'wins': 0, 'total': 0}),
        'recent_form': []
    })
    
    for idx, row in df.iterrows():
        winner = row['winner_name']
        loser = row['loser_name']
        surface = row['surface'] if pd.notna(row['surface']) else 'Unknown'
        
        # Update winner stats
        player_stats[winner]['matches'].append(1)
        player_stats[winner]['surface_stats'][surface]['wins'] += 1
        player_stats[winner]['surface_stats'][surface]['total'] += 1
        player_stats[winner]['recent_form'].append(1)
        if len(player_stats[winner]['recent_form']) > lookback_matches:
            player_stats[winner]['recent_form'].pop(0)
        
        # Update loser stats
        player_stats[loser]['matches'].append(0)
        player_stats[loser]['surface_stats'][surface]['total'] += 1
        player_stats[loser]['recent_form'].append(0)
        if len(player_stats[loser]['recent_form']) > lookback_matches:
            player_stats[loser]['recent_form'].pop(0)
    
    return player_stats

def compute_h2h(df):
    """Compute head-to-head records"""
    h2h = defaultdict(lambda: defaultdict(int))
    
    for idx, row in df.iterrows():
        winner = row['winner_name']
        loser = row['loser_name']
        h2h[winner][loser] += 1
    
    return h2h

def extract_player_metadata(df):
    """Extract latest rank and age for each player"""
    player_metadata = {}
    
    for player_col, rank_col, age_col in [
        ('winner_name', 'winner_rank', 'winner_age'),
        ('loser_name', 'loser_rank', 'loser_age')
    ]:
        for player in df[player_col].unique():
            if pd.isna(player):
                continue
            
            player_matches = df[df[player_col] == player].dropna(subset=[rank_col, age_col])
            if len(player_matches) > 0:
                latest = player_matches.iloc[-1]
                player_metadata[player] = {
                    'rank': latest[rank_col],
                    'age': latest[age_col]
                }
    
    return player_metadata

def get_player_features(player, opponent, surface, player_stats, h2h, player_metadata, elo_ratings):
    """Extract features for a player given current context"""
    features = {}
    
    # Rank and age from metadata
    if player in player_metadata:
        features['rank'] = player_metadata[player]['rank']
        features['age'] = player_metadata[player]['age']
    else:
        features['rank'] = 500
        features['age'] = 25
    
    # ELO rating (most important feature!)
    if player in elo_ratings:
        features['elo'] = elo_ratings[player]
    else:
        features['elo'] = 1500  # Default ELO for unknown players
    
    # Career statistics
    if player in player_stats:
        total_matches = len(player_stats[player]['matches'])
        total_wins = sum(player_stats[player]['matches'])
        features['career_win_rate'] = total_wins / total_matches if total_matches > 0 else 0.5
        features['total_matches'] = min(total_matches, 500)
        
        recent = player_stats[player]['recent_form']
        features['recent_win_rate'] = sum(recent) / len(recent) if recent else 0.5
        features['recent_matches'] = len(recent)
        
        if surface in player_stats[player]['surface_stats']:
            surf_wins = player_stats[player]['surface_stats'][surface]['wins']
            surf_total = player_stats[player]['surface_stats'][surface]['total']
            features['surface_win_rate'] = surf_wins / surf_total if surf_total > 0 else 0.5
            features['surface_matches'] = min(surf_total, 100)
        else:
            features['surface_win_rate'] = 0.5
            features['surface_matches'] = 0
    else:
        features['career_win_rate'] = 0.5
        features['total_matches'] = 0
        features['recent_win_rate'] = 0.5
        features['recent_matches'] = 0
        features['surface_win_rate'] = 0.5
        features['surface_matches'] = 0
    
    # Head-to-head
    if player in h2h and opponent in h2h[player]:
        h2h_wins = h2h[player][opponent]
        h2h_losses = h2h[opponent][player] if opponent in h2h and player in h2h[opponent] else 0
        h2h_total = h2h_wins + h2h_losses
        features['h2h_win_rate'] = h2h_wins / h2h_total if h2h_total > 0 else 0.5
        features['h2h_matches'] = min(h2h_total, 20)
    else:
        features['h2h_win_rate'] = 0.5
        features['h2h_matches'] = 0
    
    return features

print("Computing player statistics...")
player_stats = compute_player_stats(df)
h2h = compute_h2h(df)
player_metadata = extract_player_metadata(df)

print(f"Found metadata for {len(player_metadata)} players")

# ==== 4. Build Training Dataset ====
print("Building feature matrix...")

train_data = []
labels = []

min_date = df['tourney_date'].min() + pd.Timedelta(days=180)
df_train = df[df['tourney_date'] >= min_date].copy()

# Note: For training, we don't have real-time ELO, so we'll use a simpler proxy
# In production, we'll use real ELO ratings for better predictions
for idx, row in df_train.iterrows():
    if pd.isna(row['winner_name']) or pd.isna(row['loser_name']):
        continue
    
    surface = row['surface'] if pd.notna(row['surface']) else 'Unknown'
    
    # For training, estimate ELO from rank (inverse relationship)
    # This is a rough approximation: ELO ≈ 2200 - (rank * 3)
    elo_estimates = {}
    if pd.notna(row['winner_rank']):
        elo_estimates[row['winner_name']] = max(1200, 2200 - row['winner_rank'] * 3)
    if pd.notna(row['loser_rank']):
        elo_estimates[row['loser_name']] = max(1200, 2200 - row['loser_rank'] * 3)
    
    p1_features = get_player_features(
        row['winner_name'], row['loser_name'], surface, 
        player_stats, h2h, player_metadata, elo_estimates
    )
    p2_features = get_player_features(
        row['loser_name'], row['winner_name'], surface,
        player_stats, h2h, player_metadata, elo_estimates
    )
    
    # Compute differential features including ELO
    match_features = {
        'elo_diff': p1_features['elo'] - p2_features['elo'],
        'rank_diff': p2_features['rank'] - p1_features['rank'],
        'age_diff': p1_features['age'] - p2_features['age'],
        'career_wr_diff': p1_features['career_win_rate'] - p2_features['career_win_rate'],
        'recent_wr_diff': p1_features['recent_win_rate'] - p2_features['recent_win_rate'],
        'surface_wr_diff': p1_features['surface_win_rate'] - p2_features['surface_win_rate'],
        'h2h_advantage': p1_features['h2h_win_rate'] - 0.5,
        'exp_diff': p1_features['total_matches'] - p2_features['total_matches'],
        'surface_exp_diff': p1_features['surface_matches'] - p2_features['surface_matches'],
        'p1_rank': p1_features['rank'],
        'p2_rank': p2_features['rank'],
        'p1_elo': p1_features['elo'],
        'p2_elo': p2_features['elo'],
        'surface_Hard': 1 if surface == 'Hard' else 0,
        'surface_Clay': 1 if surface == 'Clay' else 0,
        'surface_Grass': 1 if surface == 'Grass' else 0,
        'surface_Carpet': 1 if surface == 'Carpet' else 0,
    }
    
    train_data.append(list(match_features.values()))
    labels.append(1)
    
    # Flipped version
    match_features_flipped = {
        'elo_diff': p2_features['elo'] - p1_features['elo'],
        'rank_diff': p1_features['rank'] - p2_features['rank'],
        'age_diff': p2_features['age'] - p1_features['age'],
        'career_wr_diff': p2_features['career_win_rate'] - p1_features['career_win_rate'],
        'recent_wr_diff': p2_features['recent_win_rate'] - p1_features['recent_win_rate'],
        'surface_wr_diff': p2_features['surface_win_rate'] - p1_features['surface_win_rate'],
        'h2h_advantage': p2_features['h2h_win_rate'] - 0.5,
        'exp_diff': p2_features['total_matches'] - p1_features['total_matches'],
        'surface_exp_diff': p2_features['surface_matches'] - p1_features['surface_matches'],
        'p1_rank': p2_features['rank'],
        'p2_rank': p1_features['rank'],
        'p1_elo': p2_features['elo'],
        'p2_elo': p1_features['elo'],
        'surface_Hard': 1 if surface == 'Hard' else 0,
        'surface_Clay': 1 if surface == 'Clay' else 0,
        'surface_Grass': 1 if surface == 'Grass' else 0,
        'surface_Carpet': 1 if surface == 'Carpet' else 0,
    }
    
    train_data.append(list(match_features_flipped.values()))
    labels.append(0)

feature_names = list(match_features.keys())
X = np.array(train_data, dtype=np.float32)
y = np.array(labels, dtype=np.float32)

print(f"Dataset size: {len(X)} samples, {X.shape[1]} features")

# ==== 5. Preprocessing ====
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

# ==== 6. Enhanced Model Architecture ====
class EnhancedTennisNN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

model = EnhancedTennisNN(X.shape[1]).to(device)
criterion = nn.BCELoss()
optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

# ==== 7. Training ====
X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(device)
X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(device)

batch_size = 512
best_loss = float('inf')
patience_counter = 0

print("\nTraining model...")
for epoch in range(100):
    model.train()
    perm = torch.randperm(X_train_t.shape[0])
    epoch_loss = 0
    
    for i in range(0, X_train_t.shape[0], batch_size):
        idx = perm[i:i+batch_size]
        batch_x = X_train_t[idx]
        batch_y = y_train_t[idx]
        
        optimizer.zero_grad()
        y_pred = model(batch_x)
        loss = criterion(y_pred, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    model.eval()
    with torch.no_grad():
        val_pred = model(X_test_t)
        val_loss = criterion(val_pred, y_test_t).item()
        val_acc = ((val_pred > 0.5).float() == y_test_t).float().mean().item()
    
    scheduler.step(val_loss)
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}: Train Loss={epoch_loss/len(X_train):.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.3f}")
    
    if val_loss < best_loss:
        best_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "best_tennis_model_elo.pth")
    else:
        patience_counter += 1
        if patience_counter >= 20:
            print("Early stopping triggered")
            break

model.load_state_dict(torch.load("best_tennis_model_elo.pth"))

# ==== 8. Evaluation ====
model.eval()
with torch.no_grad():
    preds = model(X_test_t)
    pred_labels = (preds > 0.5).float()
    acc = (pred_labels == y_test_t).float().mean().item()
    
    from sklearn.metrics import roc_auc_score, log_loss
    auc = roc_auc_score(y_test_t.cpu().numpy(), preds.cpu().numpy())
    logloss = log_loss(y_test_t.cpu().numpy(), preds.cpu().numpy())
    
    print(f"\n=== Final Results ===")
    print(f"Test Accuracy: {acc:.3f}")
    print(f"ROC AUC: {auc:.3f}")
    print(f"Log Loss: {logloss:.3f}")

# ==== 9. Save Everything ====
print("\nSaving model and metadata...")

player_stats_dict = {}
for player, stats in player_stats.items():
    player_stats_dict[player] = {
        'matches': stats['matches'],
        'surface_stats': dict(stats['surface_stats']),
        'recent_form': stats['recent_form']
    }

h2h_dict = {}
for p1, opponents in h2h.items():
    h2h_dict[p1] = dict(opponents)

torch.save({
    "model_state": model.state_dict(),
    "scaler": scaler,
    "feature_names": feature_names,
    "player_stats": player_stats_dict,
    "h2h": h2h_dict,
    "player_metadata": player_metadata,
    "current_elo_ratings": current_elo_ratings
}, "enhanced_tennis_model_elo.pth")

print("Training complete! Model saved as 'enhanced_tennis_model_elo.pth'")
print(f"ELO ratings saved for {len(current_elo_ratings)} players")