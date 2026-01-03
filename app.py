import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from collections import defaultdict

# ==== Model Definition ====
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

# ==== Load Model and Data ====
@st.cache_resource
def load_model():
    checkpoint = torch.load("enhanced_tennis_model_elo.pth", map_location="cpu", weights_only=False)
    
    feature_names = checkpoint["feature_names"]
    scaler = checkpoint["scaler"]
    player_stats = defaultdict(lambda: {
        'matches': [],
        'surface_stats': defaultdict(lambda: {'wins': 0, 'total': 0}),
        'recent_form': []
    })
    player_stats.update(checkpoint["player_stats"])
    
    h2h = defaultdict(lambda: defaultdict(int))
    h2h.update(checkpoint["h2h"])
    
    player_metadata = checkpoint["player_metadata"]
    saved_elo_ratings = checkpoint.get("current_elo_ratings", {})
    
    model = EnhancedTennisNN(len(feature_names))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    
    return model, scaler, feature_names, player_stats, h2h, player_metadata, saved_elo_ratings

model, scaler, feature_names, player_stats, h2h, player_metadata, saved_elo_ratings = load_model()

# ==== Load ELO Ratings from CSV ====
@st.cache_data
def load_elo_from_csv(csv_path):
    """Load ELO ratings from CSV file"""
    try:
        elo_df = pd.read_csv(csv_path)
        elo_ratings = {}
        
        # Assuming CSV has columns: Player, Elo
        if 'Player' in elo_df.columns and 'Elo' in elo_df.columns:
            for _, row in elo_df.iterrows():
                player = row['Player']
                elo = row['Elo']
                if pd.notna(player) and pd.notna(elo):
                    elo_ratings[player] = float(elo)
        
        return elo_ratings
    except Exception as e:
        st.error(f"Could not load ELO ratings from CSV: {e}")
        return {}

# Load ELO ratings from CSV
elo_csv_path = "elo.csv"  # Adjust path as needed
csv_elo_ratings = load_elo_from_csv(elo_csv_path)

# Use CSV ELO ratings (prioritize over saved ones)
current_elo_ratings = csv_elo_ratings if csv_elo_ratings else saved_elo_ratings

# ==== Helper Functions ====
def get_player_features(player, opponent, surface, player_metadata, elo_ratings, rank_override=None, age_override=None):
    """Extract features for a player"""
    features = {}
    
    # Rank and age
    if rank_override is not None:
        features['rank'] = rank_override
    elif player in player_metadata:
        features['rank'] = player_metadata[player]['rank']
    else:
        features['rank'] = 500
    
    if age_override is not None:
        features['age'] = age_override
    elif player in player_metadata:
        features['age'] = player_metadata[player]['age']
    else:
        features['age'] = 25
    
    # ELO rating (prioritize live data)
    if player in elo_ratings:
        features['elo'] = elo_ratings[player]
    else:
        # Estimate from rank if not available
        features['elo'] = max(1200, 2200 - features['rank'] * 3)
    
    # Career stats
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
    
    # H2H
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

def get_all_players():
    return sorted(list(player_stats.keys()))

# ==== UI ====
st.set_page_config(page_title="Tennis Match Predictor with ELO", page_icon="🎾", layout="wide")

st.title("🎾 Advanced Tennis Match Predictor with ELO Ratings")
st.markdown("Predictions powered by **real-time ELO ratings** from Tennis Abstract + comprehensive player statistics")

# Sidebar
with st.sidebar:
    st.header("📊 About")
    st.info("""
    This predictor uses:
    - **ELO ratings** from CSV file
    - Career & recent form
    - Surface-specific performance
    - Head-to-head records
    - ATP rankings & age
    - Deep neural network
    """)
    
    st.success(f"✅ ELO ratings loaded  {len(current_elo_ratings)} players")
    
    st.markdown("---")
    st.metric("Players in Database", len(player_stats))
    st.metric("Players with ELO", len(current_elo_ratings))
    
    if st.button("🔄 Reload ELO from CSV"):
        st.cache_data.clear()
        st.rerun()

# Main interface
all_players = get_all_players()

col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Player 1")
    p1_name = st.selectbox(
        "Select Player 1", 
        all_players, 
        index=all_players.index("Jannik Sinner") if "Jannik Sinner" in all_players else 0, 
        key="p1"
    )
    
    # Auto-fill
    if p1_name in player_metadata:
        p1_rank_default = int(player_metadata[p1_name]['rank'])
        p1_age_default = int(player_metadata[p1_name]['age'])
    else:
        p1_rank_default = 100
        p1_age_default = 25
    
    # Show ELO
    if p1_name in current_elo_ratings:
        st.metric("Current ELO", f"{current_elo_ratings[p1_name]:.1f}", help="Live from Tennis Abstract")
    else:
        estimated_elo = max(1200, 2200 - p1_rank_default * 3)
        st.metric("Estimated ELO", f"~{estimated_elo:.0f}", help="Estimated from rank")
    
    st.caption(f"Rank: #{p1_rank_default} | Age: {p1_age_default}")

with col2:
    st.subheader("👤 Player 2")
    p2_name = st.selectbox(
        "Select Player 2", 
        all_players, 
        index=all_players.index("Carlos Alcaraz") if "Carlos Alcaraz" in all_players else 1, 
        key="p2"
    )
    
    # Auto-fill
    if p2_name in player_metadata:
        p2_rank_default = int(player_metadata[p2_name]['rank'])
        p2_age_default = int(player_metadata[p2_name]['age'])
    else:
        p2_rank_default = 100
        p2_age_default = 25
    
    # Show ELO
    if p2_name in current_elo_ratings:
        st.metric("Current ELO", f"{current_elo_ratings[p2_name]:.1f}", help="Live from Tennis Abstract")
    else:
        estimated_elo = max(1200, 2200 - p2_rank_default * 3)
        st.metric("Estimated ELO", f"~{estimated_elo:.0f}", help="Estimated from rank")
    
    st.caption(f"Rank: #{p2_rank_default} | Age: {p2_age_default}")

st.markdown("---")

surface = st.selectbox("🏟️ Court Surface", ["Hard", "Clay", "Grass", "Carpet"])

# Advanced options
with st.expander("⚙️ Advanced Options (Optional)"):
    col1, col2 = st.columns(2)
    with col1:
        override_p1 = st.checkbox("Override Player 1 data", key="override_p1")
        if override_p1:
            p1_rank = st.number_input("Rank", 1, 500, p1_rank_default, key="p1_rank")
            p1_age = st.number_input("Age", 16, 45, p1_age_default, key="p1_age")
        else:
            p1_rank = None
            p1_age = None
    
    with col2:
        override_p2 = st.checkbox("Override Player 2 data", key="override_p2")
        if override_p2:
            p2_rank = st.number_input("Rank", 1, 500, p2_rank_default, key="p2_rank")
            p2_age = st.number_input("Age", 16, 45, p2_age_default, key="p2_age")
        else:
            p2_rank = None
            p2_age = None

# Detailed stats
if st.checkbox("📊 Show Detailed Player Statistics"):
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"📊 {p1_name}")
        if p1_name in player_stats:
            p1_data = player_stats[p1_name]
            total = len(p1_data['matches'])
            wins = sum(p1_data['matches'])
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Career Win Rate", f"{(wins/total*100):.1f}%")
                st.metric("Total Matches", total)
            with col_b:
                if p1_name in player_metadata:
                    st.metric("ATP Rank", f"#{int(player_metadata[p1_name]['rank'])}")
                if p1_name in current_elo_ratings:
                    st.metric("ELO Rating", f"{current_elo_ratings[p1_name]:.0f}")
            
            if surface in p1_data['surface_stats']:
                surf = p1_data['surface_stats'][surface]
                st.metric(f"{surface} Win Rate", f"{(surf['wins']/surf['total']*100):.1f}%")
    
    with col2:
        st.subheader(f"📊 {p2_name}")
        if p2_name in player_stats:
            p2_data = player_stats[p2_name]
            total = len(p2_data['matches'])
            wins = sum(p2_data['matches'])
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Career Win Rate", f"{(wins/total*100):.1f}%")
                st.metric("Total Matches", total)
            with col_b:
                if p2_name in player_metadata:
                    st.metric("ATP Rank", f"#{int(player_metadata[p2_name]['rank'])}")
                if p2_name in current_elo_ratings:
                    st.metric("ELO Rating", f"{current_elo_ratings[p2_name]:.0f}")
            
            if surface in p2_data['surface_stats']:
                surf = p2_data['surface_stats'][surface]
                st.metric(f"{surface} Win Rate", f"{(surf['wins']/surf['total']*100):.1f}%")
    
    # H2H
    if p1_name in h2h and p2_name in h2h[p1_name]:
        p1_wins = h2h[p1_name][p2_name]
        p2_wins = h2h[p2_name][p1_name] if p2_name in h2h and p1_name in h2h[p2_name] else 0
        st.info(f"**Head-to-Head:** {p1_name} {p1_wins} - {p2_wins} {p2_name}")

st.markdown("---")

if st.button("🎯 Predict Match Outcome", type="primary", use_container_width=True):
    p1_features = get_player_features(p1_name, p2_name, surface, player_metadata, current_elo_ratings, p1_rank, p1_age)
    p2_features = get_player_features(p2_name, p1_name, surface, player_metadata, current_elo_ratings, p2_rank, p2_age)
    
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
    
    X_new = np.array([[match_features[f] for f in feature_names]])
    X_new = scaler.transform(X_new)
    X_t = torch.tensor(X_new, dtype=torch.float32)
    
    with torch.no_grad():
        prob = model(X_t).item()
    
    # Display results
    st.markdown("### 🏆 Prediction Results")
    
    col1, col2, col3 = st.columns([2, 1, 2])
    
    with col1:
        st.metric(
            label=p1_name,
            value=f"{prob*100:.1f}%",
            delta="Favorite" if prob > 0.5 else None
        )
    
    with col2:
        st.markdown("<h3 style='text-align: center;'>VS</h3>", unsafe_allow_html=True)
    
    with col3:
        st.metric(
            label=p2_name,
            value=f"{(1-prob)*100:.1f}%",
            delta="Favorite" if prob < 0.5 else None
        )
    
    confidence = abs(prob - 0.5) * 2
    if confidence > 0.6:
        st.success("🎯 High confidence prediction")
    elif confidence > 0.3:
        st.info("📊 Moderate confidence prediction")
    else:
        st.warning("⚠️ Low confidence - very close match")
    
    st.progress(prob)
    
    # Key factors
    with st.expander("🔍 Key Factors"):
        factors = []
        
        elo_diff = match_features['elo_diff']
        if abs(elo_diff) > 50:
            factors.append(f"• **ELO difference**: {elo_diff:+.0f} points")
        
        if abs(match_features['rank_diff']) > 50:
            factors.append(f"• **Ranking difference**: {int(abs(match_features['rank_diff']))} positions")
        
        if abs(match_features['surface_wr_diff']) > 0.1:
            factors.append(f"• **{surface} performance**: {match_features['surface_wr_diff']:+.1%}")
        
        if abs(match_features['h2h_advantage']) > 0.1:
            factors.append(f"• **H2H advantage**: {p1_features['h2h_win_rate']:.1%}")
        
        if factors:
            for factor in factors:
                st.markdown(factor)
        else:
            st.markdown("• Players are evenly matched")

st.markdown("---")
st.caption("⚠️ Predictions use ELO ratings from CSV file. Rankings/ages auto-filled from latest data (2022-2024).")