import torch
import os
from math import radians, cos, sin, asin, sqrt
from tqdm import tqdm

class CAGNN_GraphBuilder:
    def __init__(self, loader, config):
        self.loader = loader
        self.cfg = config
        
        if os.path.exists(self.cfg.CACHE_GRAPH_PATH):
             print(f"🕸️ Graph already exists at {self.cfg.CACHE_GRAPH_PATH}")
        else:
             print("🏗️ Building Context-Adaptive Graph...")
             self.build_graph()

    def haversine(self, lat1, lon1, lat2, lon2):
        R = 6371 
        dLat = radians(lat2 - lat1)
        dLon = radians(lon2 - lon1)
        a = sin(dLat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dLon/2)**2
        return R * 2 * asin(sqrt(a))

    def get_spatial_bin(self, dist_km):
        if dist_km <= 0.1: return 0
        elif dist_km <= 0.5: return 1
        elif dist_km <= 1.0: return 2
        elif dist_km <= 2.0: return 3
        elif dist_km <= 5.0: return 4
        elif dist_km <= 10.0: return 5
        elif dist_km <= 20.0: return 6
        elif dist_km <= 50.0: return 7
        elif dist_km <= 100.0: return 8
        else: return 9
        
    def build_graph(self):
        transitions = {}
        poi_meta = self.loader.poi_meta
        
        for sample in tqdm(self.loader.train_data, desc="Scanning Edges"):
            seq = sample['poi_seq']
            if isinstance(seq, torch.Tensor): seq = seq.tolist()
            for i in range(len(seq) - 1):
                u, v = seq[i], seq[i+1]
                if u == 0 or v == 0: continue
                if (u, v) not in transitions: transitions[(u, v)] = 0
                transitions[(u, v)] += 1

        src, dst, weights, attrs = [], [], [], []
        
        for (u, v), count in transitions.items():
            src.append(u); dst.append(v); weights.append(count)
            
            meta_u, meta_v = poi_meta.get(u), poi_meta.get(v)
            dist_bin, cat_match = 0, 0 # پیش‌فرض
            
            if meta_u and meta_v:
                dist = self.haversine(meta_u['lat'], meta_u['lon'], meta_v['lat'], meta_v['lon'])
                
                # <--- تغییر اینجاست --->
                dist_bin = self.get_spatial_bin(dist)
                
                cat_match = 1 if meta_u['cat_idx'] == meta_v['cat_idx'] else 0
            attrs.append([dist_bin, cat_match])

        print("🔄 Adding Self-Loops...")
        for i in range(1, self.loader.num_pois):
            # اگر یال (i, i) وجود ندارد، اضافه کن
            if i not in src or i not in dst: # چک ساده (می‌توان دقیق‌تر هم چک کرد)
                 pass # در لیست‌های پایتون چک کردن کند است، بهتر است همیشه اضافه کنیم
            
            # استراتژی بهتر: همیشه Self-loop را با وزن ۱ و فاصله ۰ اضافه می‌کنیم
            src.append(i)
            dst.append(i)
            weights.append(1.0) # وزن پیش‌فرض
            # ویژگی یال خود-به-خود: فاصله ۰ (Bin 0)، تطابق کتگوری ۱
            attrs.append([0, 1])
            
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        
        edge_weight = torch.tensor(weights, dtype=torch.float)
        edge_weight = edge_weight / edge_weight.max() if edge_weight.max() > 0 else edge_weight
        
        # --- تغییر مهم اینجاست ---
        # قبلاً float بود، الان باید long باشد چون ایندکس هستند
        edge_attr = torch.tensor(attrs, dtype=torch.long) 
        # -----------------------
        
        poi_cats = torch.zeros(self.loader.num_pois, dtype=torch.long)
        for i, m in poi_meta.items(): 
            if i < self.loader.num_pois: poi_cats[i] = m['cat_idx']

        graph_data = {
            'edge_index': edge_index, 'edge_weight': edge_weight,
            'edge_attr': edge_attr, 'poi_cats': poi_cats
        }
        torch.save(graph_data, self.cfg.CACHE_GRAPH_PATH)
        print(f"✅ Graph saved for {self.cfg.CITY}")