import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import torch

class CAGNN_DataLoader:
    def __init__(self, config):
        self.cfg = config
        
        if os.path.exists(self.cfg.CACHE_DATA_PATH):
            print(f"✅ Found cached data for {self.cfg.CITY}: {self.cfg.CACHE_DATA_PATH}")
            self.load_from_cache()
        else:
            self.process_raw_data()

    def process_raw_data(self):
        print(f"🔪 Starting Processing for {self.cfg.CITY}...")
        
        # خواندن فایل‌ها (مشابه قبل)
        poi_path = os.path.join(self.cfg.DATA_RAW_DIR, 'dataset_TIST2015_POIs.txt')
        checkin_path = os.path.join(self.cfg.DATA_RAW_DIR, 'dataset_TIST2015_Checkins.txt')
        
        df_pois = pd.read_csv(poi_path, sep='\t', header=None, usecols=[0,1,2,3,4],
                              names=['venue_id', 'lat', 'lon', 'category', 'country'])
        
        box = self.cfg.get_box()
        df_pois = df_pois[
            (df_pois['lat'].between(box['lat_min'], box['lat_max'])) &
            (df_pois['lon'].between(box['lon_min'], box['lon_max']))
        ]
        valid_venues = set(df_pois['venue_id'])
        
        df_checkins = pd.read_csv(checkin_path, sep='\t', header=None, 
                                  names=['user_id', 'venue_id', 'utc', 'offset'])
        
        df = df_checkins[df_checkins['venue_id'].isin(valid_venues)].copy()
        df = pd.merge(df, df_pois, on='venue_id')
        
        df['time'] = pd.to_datetime(df['utc'], format='%a %b %d %H:%M:%S +0000 %Y')
        df['local_time'] = df['time'] + pd.to_timedelta(df['offset'], unit='m')
        df['hour'] = df['local_time'].dt.hour
        df = df.sort_values(['user_id', 'local_time'])

        # فیلترینگ بازگشتی
        print("🔄 Running Recursive Filtering...")
        while True:
            start_len = len(df)
            poi_counts = df['venue_id'].value_counts()
            valid_pois = poi_counts[poi_counts >= self.cfg.MIN_POI_INTERACTIONS].index
            df = df[df['venue_id'].isin(valid_pois)]
            
            user_counts = df['user_id'].value_counts()
            valid_users = user_counts[user_counts >= self.cfg.MIN_USER_CHECKINS].index
            df = df[df['user_id'].isin(valid_users)]
            
            if len(df) == start_len: break

        # انکدینگ
        self.poi_enc = LabelEncoder()
        df['poi_idx'] = self.poi_enc.fit_transform(df['venue_id']) + 1 
        self.num_pois = len(self.poi_enc.classes_) + 1
        
        self.cat_enc = LabelEncoder()
        df['cat_idx'] = self.cat_enc.fit_transform(df['category']) + 1
        self.num_cats = len(self.cat_enc.classes_) + 1
        
        # <--- تغییر جدید: User Encoding برای فرمول 13 --->
        self.user_enc = LabelEncoder()
        df['user_idx'] = self.user_enc.fit_transform(df['user_id']) + 1
        self.num_users = len(self.user_enc.classes_) + 1

        temp_meta = df.drop_duplicates('poi_idx').set_index('poi_idx')
        self.poi_meta = temp_meta[['lat', 'lon', 'cat_idx']].to_dict('index')

        # --- محاسبه توزیع‌های دوگانه (Src و Dst) طبق فرمول 6 ---
        print("📊 Computing Dual Spatial Distributions...")
        
        # 1. توزیع زمانی (تغییر نکرده)
        self.poi_time_dist = np.zeros((self.num_pois, 24), dtype=np.float32)
        time_counts = df.groupby(['poi_idx', 'hour']).size().unstack(fill_value=0)
        for idx, row in time_counts.iterrows():
            total = row.sum()
            if total > 0: self.poi_time_dist[idx] = row.values / total

        # 2. توزیع‌های مکانی (Src و Dst)
        self.poi_dist_src = np.zeros((self.num_pois, 10), dtype=np.float32) # وقتی از اینجا می‌روند
        self.poi_dist_dst = np.zeros((self.num_pois, 10), dtype=np.float32) # وقتی به اینجا می‌آیند
        
        from math import radians, cos, sin, asin, sqrt
        def haversine_np(lat1, lon1, lat2, lon2):
            R = 6371
            dLat = np.radians(lat2 - lat1)
            dLon = np.radians(lon2 - lon1)
            a = np.sin(dLat/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dLon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            return R * c

        # جمع‌آوری تمام انتقال‌ها
        transitions = []
        for u, group in df.groupby('user_idx'):
            seq = group['poi_idx'].tolist()
            for i in range(len(seq) - 1):
                transitions.append((seq[i], seq[i+1]))
        
        # شمارش
        src_counts = {i: [0]*10 for i in range(self.num_pois)}
        dst_counts = {i: [0]*10 for i in range(self.num_pois)}
        
        def get_spatial_bin(dist_km):
            if dist_km <= 0.1: return 0   # زیر 100 متر
            elif dist_km <= 0.5: return 1 # 100 تا 500 متر
            elif dist_km <= 1.0: return 2 # 500 متر تا 1 کیلومتر
            elif dist_km <= 2.0: return 3
            elif dist_km <= 5.0: return 4
            elif dist_km <= 10.0: return 5
            elif dist_km <= 20.0: return 6
            elif dist_km <= 50.0: return 7
            elif dist_km <= 100.0: return 8
            else: return 9 # بالای 100 کیلومتر (نویز)

        # تغییر در حلقه محاسبه توزیع‌ها
        for p1, p2 in tqdm(transitions, desc="Spatial Calc"):
            if p1 not in self.poi_meta or p2 not in self.poi_meta: continue
            m1, m2 = self.poi_meta[p1], self.poi_meta[p2]
            dist = haversine_np(m1['lat'], m1['lon'], m2['lat'], m2['lon'])
            
            # <--- تغییر اینجاست: استفاده از تابع جدید --->
            bin_idx = get_spatial_bin(dist) 
            
            src_counts[p1][bin_idx] += 1
            dst_counts[p2][bin_idx] += 1
        # نرمال‌سازی
        for p in range(self.num_pois):
            # Src Distribution
            total_s = sum(src_counts[p])
            if total_s > 0: self.poi_dist_src[p] = np.array(src_counts[p]) / total_s
            
            # Dst Distribution
            total_d = sum(dst_counts[p])
            if total_d > 0: self.poi_dist_dst[p] = np.array(dst_counts[p]) / total_d

        # ساخت توالی‌ها (به همراه User ID)
        self.train_data, self.val_data, self.test_data = [], [], []
        
        for u_idx, group in tqdm(df.groupby('user_idx'), desc="Splitting"):
            full_seq = group['poi_idx'].tolist()
            full_hours = group['hour'].tolist()
            
            if len(full_seq) < self.cfg.MIN_TRAJ_LENGTH: continue

            train_idx = int(len(full_seq) * 0.8)
            val_idx = int(len(full_seq) * 0.9)
            
            # تابع کمکی که user_idx را هم ذخیره می‌کند
            def make_samples(seq, hours, u_id):
                samples = []
                for i in range(1, len(seq)):
                    start = max(0, i - self.cfg.MAX_SEQ_LEN)
                    x_seq = seq[start:i]
                    x_hour = hours[start:i]
                    y = seq[i]
                    if len(x_seq) < 1: continue
                    # اضافه شدن user_idx
                    samples.append({'poi_seq': x_seq, 'hour_seq': x_hour, 'user': u_id, 'target': y})
                return samples

            self.train_data.extend(make_samples(full_seq[:train_idx], full_hours[:train_idx], u_idx))
            
            val_samples = make_samples(full_seq[:val_idx], full_hours[:val_idx], u_idx)
            train_len = len(make_samples(full_seq[:train_idx], full_hours[:train_idx], u_idx))
            self.val_data.extend(val_samples[train_len:])
            
            test_samples = make_samples(full_seq, full_hours, u_idx)
            val_len = len(val_samples)
            self.test_data.extend(test_samples[val_len:])
            
        self.save_to_cache()

    def save_to_cache(self):
        with open(self.cfg.CACHE_DATA_PATH, 'wb') as f:
            pickle.dump({
                'train': self.train_data, 'val': self.val_data, 'test': self.test_data,
                'num_pois': self.num_pois, 'num_cats': self.num_cats, 
                'num_users': self.num_users, # ذخیره تعداد کاربران
                'poi_meta': self.poi_meta,
                'poi_time_dist': self.poi_time_dist,
                'poi_dist_src': self.poi_dist_src, # ذخیره هر دو توزیع
                'poi_dist_dst': self.poi_dist_dst
            }, f)

    def load_from_cache(self):
        with open(self.cfg.CACHE_DATA_PATH, 'rb') as f:
            d = pickle.load(f)
            self.train_data, self.val_data, self.test_data = d['train'], d['val'], d['test']
            self.num_pois, self.num_cats = d['num_pois'], d['num_cats']
            self.num_users = d.get('num_users', 10000) # Fallback if old cache
            self.poi_meta = d['poi_meta']
            self.poi_time_dist = d['poi_time_dist']
            self.poi_dist_src = d['poi_dist_src']
            self.poi_dist_dst = d['poi_dist_dst']