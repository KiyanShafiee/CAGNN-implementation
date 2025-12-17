import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataloader import CAGNN_DataLoader
from train import TrajectoryDataset, collate_fn, DEVICE
import numpy as np

# ==========================================
# 1. Simple LSTM Baseline
# ==========================================
class LSTM_Recommender(nn.Module):
    def __init__(self, num_pois, embed_dim=64, hidden_dim=64):
        super(LSTM_Recommender, self).__init__()
        self.poi_emb = nn.Embedding(num_pois, embed_dim)
        # فقط توالی را یاد می‌گیرد، بدون گراف و بدون زمان/مکان
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_pois)

    def forward(self, poi_seq):
        # poi_seq: (Batch, Seq)
        emb = self.poi_emb(poi_seq) 
        output, (h_n, c_n) = self.lstm(emb)
        # آخرین خروجی LSTM
        final_hidden = output[:, -1, :] 
        logits = self.fc(final_hidden)
        return logits

# ==========================================
# 2. TopPopular Baseline
# ==========================================
class TopPopular:
    def __init__(self, train_data, num_pois):
        self.num_pois = num_pois
        counts = np.zeros(num_pois)
        for traj in train_data:
            for poi in traj['poi_seq']:
                counts[poi] += 1
        # پیدا کردن پربازدیدترین‌ها (نزولی)
        self.top_k = np.argsort(counts)[::-1]
    
    def predict(self, batch_size, k=20):
        # برای همه یک چیز ثابت پیشنهاد می‌دهد
        return torch.tensor(self.top_k[:k]).unsqueeze(0).repeat(batch_size, 1).to(DEVICE)

# ==========================================
# Evaluation Loop for Baselines
# ==========================================
def evaluate_baseline(model, test_loader, k=20, is_lstm=True):
    hits = 0
    count = 0
    
    if is_lstm:
        model.eval()
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            targets = batch['target']
            
            if is_lstm:
                logits = model(batch['poi_seq'])
                _, top_indices = torch.topk(logits, k, dim=1)
            else:
                # TopPop
                top_indices = model.predict(targets.size(0), k)
            
            # بررسی اصابت
            for i in range(len(targets)):
                if targets[i] in top_indices[i]:
                    hits += 1
            count += len(targets)
            
    return hits / count

def main():
    print("🔄 Loading Data for Baselines...")
    loader = CAGNN_DataLoader()
    test_dataset = TrajectoryDataset(loader.test_data)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)
    
    print("\n--- Baseline 1: Most Popular ---")
    pop_model = TopPopular(loader.train_data, loader.num_pois)
    acc_pop = evaluate_baseline(pop_model, test_loader, k=20, is_lstm=False)
    print(f"📊 TopPopular Recall@20: {acc_pop:.4f}")
    
    print("\n--- Baseline 2: LSTM (Training) ---")
    lstm_model = LSTM_Recommender(loader.num_pois).to(DEVICE)
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=0.001)
    train_dataset = TrajectoryDataset(loader.train_data)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=collate_fn)
    
    # آموزش سریع LSTM (مثلا 5 اپوک)
    for epoch in range(5):
        lstm_model.train()
        total_loss = 0
        criterion = nn.CrossEntropyLoss()
        
        for batch in train_loader:
            optimizer.zero_grad()
            logits = lstm_model(batch['poi_seq'])
            loss = criterion(logits, batch['target'])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"   Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")
        
    acc_lstm = evaluate_baseline(lstm_model, test_loader, k=20, is_lstm=True)
    print(f"📊 LSTM Recall@20: {acc_lstm:.4f}")

if __name__ == "__main__":
    main()