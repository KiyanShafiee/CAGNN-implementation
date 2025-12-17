import torch
import numpy as np
import pickle
from torch_geometric.data import Data
from math import radians, cos, sin, asin, sqrt
import os

# Hyper-parameters from Paper
DIST_INTERVALS = 10  # تعداد بازه‌های فاصله (برای Spatial Distribution)

class CAGNN_GraphBuilder:
    def __init__(self, data_loader):
        self.loader = data_loader
        self.num_pois = data_loader.num_pois
        self.poi_features = data_loader.poi_features
        
        print("🏗️ Building Graph and Context Features...")
        
        # ماتریس‌های ویژگی که باید پر شوند
        # 1. ویژگی زمانی (N, 24)
        self.poi_time_dist = torch.zeros((self.num_pois, 24))
        # 2. ویژگی مکانی (N, 10)
        self.poi_dist_dist = torch.zeros((self.num_pois, DIST_INTERVALS))
        # 3. ویژگی دسته‌بندی (N,)
        self.poi_cats = torch.zeros(self.num_pois, dtype=torch.long)
        
        self.edge_index = None
        self.edge_weights = None
        
        self.build_graph()
        
    def haversine(self, lat1, lon1, lat2, lon2):
        """محاسبه فاصله جغرافیایی (کیلومتر)"""
        R = 6371 
        dLat = radians(lat2 - lat1)
        dLon = radians(lon2 - lon1)
        lat1 = radians(lat1)
        lat2 = radians(lat2)
        a = sin(dLat/2)**2 + cos(lat1)*cos(lat2)*sin(dLon/2)**2
        c = 2 * asin(sqrt(a))
        return R * c

    def build_graph(self):
        # پر کردن ویژگی دسته‌بندی
        for pid, feats in self.poi_features.items():
            self.poi_cats[pid] = int(feats['cat_idx'])
            
        edges = {}   # (src, dst) -> count
        dist_list = [] # لیستی برای پیدا کردن ماکزیمم فاصله
        
        print(f"   -> Processing {len(self.loader.train_data)} training trajectories...")
        
        # --- فاز 1: ساخت یال‌ها و جمع‌آوری آمار ---
        for traj in self.loader.train_data:
            poi_seq = traj['poi_seq']
            hour_seq = traj['hour_seq']
            lat_seq = traj['lat_seq']
            lon_seq = traj['lon_seq']
            
            for i in range(len(poi_seq) - 1):
                src = poi_seq[i]
                dst = poi_seq[i+1]
                
                # A. گراف انتقال
                if src != dst: # خود-حلقه‌ها را نادیده می‌گیریم
                    edge = (src, dst)
                    edges[edge] = edges.get(edge, 0) + 1
                
                # B. آمار زمانی (Temporal)
                # POI مبدا در ساعت i بازدید شده
                self.poi_time_dist[src, hour_seq[i]] += 1
                # POI مقصد در ساعت i+1 بازدید شده
                self.poi_time_dist[dst, hour_seq[i+1]] += 1
                
                # C. محاسبه فاصله برای آمار مکانی
                d = self.haversine(lat_seq[i], lon_seq[i], lat_seq[i+1], lon_seq[i+1])
                dist_list.append(d)
                
        # --- فاز 2: نرمال‌سازی و گسسته‌سازی ---
        
        # 1. نرمال‌سازی زمانی (Probability Distribution)
        row_sums = self.poi_time_dist.sum(dim=1, keepdim=True)
        row_sums[row_sums == 0] = 1 
        self.poi_time_dist = self.poi_time_dist / row_sums
        
        # 2. گسسته‌سازی مکانی (Spatial Discretization)
        print("   -> Computing Spatial Distributions...")
        if not dist_list:
            max_dist = 1.0 # جلوگیری از خطا اگر لیست خالی بود
        else:
            # استفاده از صدک 95 برای حذف فواصل خیلی پرت (مثلا پرواز بین شهرها)
            max_dist = np.percentile(dist_list, 95) 
            
        print(f"      (Max Distance threshold set to: {max_dist:.2f} km)")

        # دوباره پیمایش می‌کنیم تا ماتریس توزیع فاصله را پر کنیم
        # این بار می‌دانیم هر فاصله در کدام "Bin" قرار می‌گیرد
        for traj in self.loader.train_data:
            poi_seq = traj['poi_seq']
            lat_seq = traj['lat_seq']
            lon_seq = traj['lon_seq']
            
            for i in range(len(poi_seq) - 1):
                src = poi_seq[i]
                
                d = self.haversine(lat_seq[i], lon_seq[i], lat_seq[i+1], lon_seq[i+1])
                
                # تبدیل فاصله پیوسته به ایندکس گسسته (0 تا 9)
                if max_dist > 0:
                    dist_idx = int((d / max_dist) * DIST_INTERVALS)
                else:
                    dist_idx = 0
                dist_idx = min(dist_idx, DIST_INTERVALS - 1)
                
                # پر کردن ماتریس: وقتی از src می‌رویم، معمولاً چه مسافتی طی می‌شود؟
                self.poi_dist_dist[src, dist_idx] += 1

        # نرمال‌سازی مکانی
        d_sums = self.poi_dist_dist.sum(dim=1, keepdim=True)
        d_sums[d_sums == 0] = 1
        self.poi_dist_dist = self.poi_dist_dist / d_sums

        # --- فاز 3: تبدیل به فرمت PyG ---
        print(f"   -> Finalizing Graph with {len(edges)} unique edges...")
        src_nodes = []
        dst_nodes = []
        weights = []
        
        for (u, v), count in edges.items():
            src_nodes.append(u)
            dst_nodes.append(v)
            weights.append(count) # وزن اولیه یال (تعداد تکرار)
            
        self.edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        self.edge_weights = torch.tensor(weights, dtype=torch.float)
        
    def get_pyg_data(self):
        """خروجی نهایی: آبجکت دیتای گراف برای مدل"""
        data = Data(
            x=torch.arange(self.num_pois), # ویژگی اولیه (فقط ID)
            edge_index=self.edge_index,
            edge_attr=self.edge_weights,
            
            # ویژگی‌های Contextual که در Attention استفاده می‌شوند
            poi_cats=self.poi_cats,        # (N,)
            poi_time=self.poi_time_dist,   # (N, 24)
            poi_dist=self.poi_dist_dist,   # (N, 10)
            
            num_nodes=self.num_pois
        )
        return data

# ==========================================
# اجرا و تست
# ==========================================
if __name__ == "__main__":
    from dataloader import CAGNN_DataLoader
    
    # 1. لود کردن دیتای پردازش شده
    # (چون فایل pkl هست، سریع لود میشه و دوباره پردازش نمیکنه)
    loader = CAGNN_DataLoader() 
    
    # 2. ساخت گراف
    builder = CAGNN_GraphBuilder(loader)
    graph_data = builder.get_pyg_data()
    
    # 3. ذخیره گراف نهایی
    torch.save(graph_data, 'data/processed/graph_data.pt')
    
    print("\n✅ Graph Built & Saved!")
    print(f"Nodes: {graph_data.num_nodes}")
    print(f"Edges: {graph_data.num_edges}")
    print(f"Sparsity: {graph_data.num_edges / (graph_data.num_nodes**2):.6f}")
    print(f"Spatial Matrix: {graph_data.poi_dist.shape}")