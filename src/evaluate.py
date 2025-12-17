import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import os
from tqdm import tqdm  # Progress bar

from model import CAGNN
from dataloader import CAGNN_DataLoader
from train import TrajectoryDataset, collate_fn  # Import dataset classes from train.py

# ==========================================
# Settings
# ==========================================
BATCH_SIZE = 64
EMBED_DIM = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
K_LIST = [1, 5, 10, 20]  # Metrics to calculate

def calculate_full_metrics(logits, targets, k_list):
    """
    Calculates Recall@K and NDCG@K for all K in k_list
    """
    metrics = {}
    for k in k_list:
        metrics[f'Recall@{k}'] = 0.0
        metrics[f'NDCG@{k}'] = 0.0
        
    # Get Top-Max_K predictions
    max_k = max(k_list)
    _, topk_indices = torch.topk(logits, max_k, dim=1) # (Batch, Max_K)
    
    batch_size = targets.size(0)
    
    for i in range(batch_size):
        target_val = targets[i].item()
        pred_list = topk_indices[i].tolist()
        
        for k in k_list:
            # Check if target is in top K
            if target_val in pred_list[:k]:
                metrics[f'Recall@{k}'] += 1.0
                
                # Calculate NDCG
                rank = pred_list[:k].index(target_val)
                metrics[f'NDCG@{k}'] += 1.0 / np.log2(rank + 2)
                
    return metrics, batch_size

def main():
    print(f"🚀 Evaluating on Device: {DEVICE}")
    
    # 1. Load Data
    print("🔄 Loading Test Data...")
    data_loader_obj = CAGNN_DataLoader()
    
    # Load Graph
    if os.path.exists('data/processed/graph_data.pt'):
        graph_data = torch.load('data/processed/graph_data.pt', weights_only=False)
        graph_data = graph_data.to(DEVICE)
    else:
        raise FileNotFoundError("Graph data not found!")

    test_dataset = TrajectoryDataset(data_loader_obj.test_data)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # 2. Load Model
    print("🔄 Loading Saved Model...")
    model = CAGNN(
        num_users=data_loader_obj.num_users,
        num_pois=data_loader_obj.num_pois,
        num_cats=data_loader_obj.num_cats,
        embed_dim=EMBED_DIM
    ).to(DEVICE)
    
    # Load weights
    if os.path.exists('best_cagnn_model.pth'):
        model.load_state_dict(torch.load('best_cagnn_model.pth', weights_only=True))
        print("✅ Model weights loaded successfully.")
    else:
        print("⚠️ Warning: 'best_cagnn_model.pth' not found. Using random weights.")

    # 3. Evaluation Loop
    model.eval()
    total_metrics = {f'Recall@{k}': 0.0 for k in K_LIST}
    total_metrics.update({f'NDCG@{k}': 0.0 for k in K_LIST})
    total_count = 0
    
    print("⚡ Starting Evaluation...")
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            logits, _, _ = model(graph_data, batch['user'], batch['poi_seq'], batch['time_seq'])
            
            batch_metrics, batch_size = calculate_full_metrics(logits, batch['target'], K_LIST)
            
            # Aggregate results
            for k, v in batch_metrics.items():
                total_metrics[k] += v
            total_count += batch_size

    # 4. Print Results
    print("\n" + "="*30)
    print("📊 FINAL RESULTS")
    print("="*30)
    
    print(f"{'Metric':<12} | {'Value':<10}")
    print("-" * 25)
    
    results = {}
    for k in K_LIST:
        r_k = total_metrics[f'Recall@{k}'] / total_count
        n_k = total_metrics[f'NDCG@{k}'] / total_count
        
        print(f"Recall@{k:<2}    | {r_k:.4f}")
        print(f"NDCG@{k:<4}    | {n_k:.4f}")
        print("-" * 25)

if __name__ == "__main__":
    main()