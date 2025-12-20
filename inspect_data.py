import torch
import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
from collections import Counter
import pandas as pd
from config import Config

def analyze_data():
    cfg = Config(city='SIN') # شهر را اینجا ست کنید
    print(f"🕵️‍♂️ Inspecting data for {cfg.CITY}...")

    # 1. Load Data
    if not os.path.exists(cfg.CACHE_DATA_PATH) or not os.path.exists(cfg.CACHE_GRAPH_PATH):
        print("❌ Data files not found! Run dataloader first.")
        return

    print("📥 Loading cache files...")
    with open(cfg.CACHE_DATA_PATH, 'rb') as f:
        data_pkl = pickle.load(f)
    
    graph_data = torch.load(cfg.CACHE_GRAPH_PATH)
    edge_index = graph_data['edge_index'].numpy()
    
    poi_dist_src = data_pkl['poi_dist_src']
    poi_dist_dst = data_pkl['poi_dist_dst']
    
    # ==========================================
    # 1. تحلیل گراف (Graph Analysis)
    # ==========================================
    num_nodes = data_pkl['num_pois']
    num_edges = edge_index.shape[1]
    density = num_edges / (num_nodes ** 2)
    
    print(f"\n📊 --- Graph Statistics ---")
    print(f"Nodes (POIs): {num_nodes}")
    print(f"Edges: {num_edges}")
    print(f"Density: {density:.6f} (Standard: 0.0001 - 0.01)")
    
    # Degree Distribution
    out_degrees = Counter(edge_index[0])
    in_degrees = Counter(edge_index[1])
    
    avg_degree = num_edges / num_nodes
    print(f"Avg Degree: {avg_degree:.2f}")
    
    isolated_nodes = num_nodes - len(set(edge_index[0]) | set(edge_index[1]))
    print(f"Isolated Nodes: {isolated_nodes} (Should be 0 or very low)")

    # Plot Degrees
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(list(out_degrees.values()), bins=50, log=True, color='blue', alpha=0.7)
    plt.title("Out-Degree Distribution (Log Scale)")
    plt.xlabel("Degree"); plt.ylabel("Count")
    
    plt.subplot(1, 2, 2)
    plt.hist(list(in_degrees.values()), bins=50, log=True, color='green', alpha=0.7)
    plt.title("In-Degree Distribution (Log Scale)")
    plt.xlabel("Degree")
    plt.tight_layout()
    plt.savefig("analysis_degree.png")
    print("✅ Saved 'analysis_degree.png'")

    # ==========================================
    # 2. تحلیل کانتکست (Context Analysis)
    # ==========================================
    print(f"\n🌍 --- Spatial & Temporal Analysis ---")
    
    # میانگین توزیع‌های مکانی در کل شهر
    # اگر منطق درست باشد، بین‌های اول (فاصله کم) باید مقدار بیشتری داشته باشند
    avg_src_dist = np.mean(poi_dist_src, axis=0)
    avg_dst_dist = np.mean(poi_dist_dst, axis=0)
    
    print("Avg Spatial Distribution (Source):", np.round(avg_src_dist, 3))
    
    # Plot Spatial
    plt.figure(figsize=(10, 5))
    x = range(10)
    plt.plot(x, avg_src_dist, label='Source Distribution (Leaving POI)', marker='o')
    plt.plot(x, avg_dst_dist, label='Destination Distribution (Arriving POI)', marker='x')
    plt.title("Average Spatial Transition Probability by Distance Bin")
    plt.xlabel("Distance Bin (0=Close, 9=Far)")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(True)
    plt.savefig("analysis_spatial.png")
    print("✅ Saved 'analysis_spatial.png'")
    
    # چک کردن باگ احتمالی: آیا سطری هست که جمعش صفر باشد؟
    zero_rows = np.where(poi_dist_src.sum(axis=1) == 0)[0]
    if len(zero_rows) > 0:
        print(f"⚠️ Warning: {len(zero_rows)} POIs have NO spatial info (Orphan nodes in distribution map).")
    
    # ==========================================
    # 3. تحلیل توالی‌ها (Sequence Analysis)
    # ==========================================
    print(f"\n📜 --- Sequence Statistics ---")
    train_data = data_pkl['train']
    
    seq_lens = [len(x['poi_seq']) for x in train_data]
    print(f"Total Train Samples: {len(train_data)}")
    print(f"Max Seq Len: {max(seq_lens)}")
    print(f"Min Seq Len: {min(seq_lens)}")
    print(f"Avg Seq Len: {np.mean(seq_lens):.2f}")
    
    plt.figure(figsize=(8, 5))
    plt.hist(seq_lens, bins=range(1, 22), color='purple', alpha=0.7, rwidth=0.8)
    plt.title("Sequence Length Distribution")
    plt.xlabel("Length")
    plt.ylabel("Count")
    plt.savefig("analysis_seq.png")
    print("✅ Saved 'analysis_seq.png'")

if __name__ == "__main__":
    analyze_data()