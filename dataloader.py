import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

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
        
        # مسیر فایل‌ها
        poi_path = os.path.join(self.cfg.DATA_RAW_DIR, 'dataset_TIST2015_POIs.txt')
        checkin_path = os.path.join(self.cfg.DATA_RAW_DIR, 'dataset_TIST2015_Checkins.txt')
        
        # 1. خواندن و فیلتر جغرافیایی
        df_pois = pd.read_csv(poi_path, sep='\t', header=None, usecols=[0,1,2,3,4],
                              names=['venue_id', 'lat', 'lon', 'category', 'country'])
        
        box = self.cfg.get_box()
        df_pois = df_pois[
            (df_pois['lat'].between(box['lat_min'], box['lat_max'])) &
            (df_pois['lon'].between(box['lon_min'], box['lon_max']))
        ]
        valid_venues = set(df_pois['venue_id'])
        
        # 2. خواندن چک‌این‌ها
        df_checkins = pd.read_csv(checkin_path, sep='\t', header=None, 
                                  names=['user_id', 'venue_id', 'utc', 'offset'])
        
        df = df_checkins[df_checkins['venue_id'].isin(valid_venues)].copy()
        df = pd.merge(df, df_pois, on='venue_id')
        
        df['time'] = pd.to_datetime(df['utc'], format='%a %b %d %H:%M:%S +0000 %Y')
        df['local_time'] = df['time'] + pd.to_timedelta(df['offset'], unit='m')
        df['hour'] = df['local_time'].dt.hour
        df = df.sort_values(['user_id', 'local_time'])

        # 3. فیلترینگ بازگشتی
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

        print(f"📊 Final Stats ({self.cfg.CITY}): Users={df['user_id'].nunique()}, POIs={df['venue_id'].nunique()}, Checkins={len(df)}")
        
        # 4. انکدینگ
        self.poi_enc = LabelEncoder()
        df['poi_idx'] = self.poi_enc.fit_transform(df['venue_id']) + 1 
        self.num_pois = len(self.poi_enc.classes_) + 1
        
        self.cat_enc = LabelEncoder()
        df['cat_idx'] = self.cat_enc.fit_transform(df['category']) + 1
        self.num_cats = len(self.cat_enc.classes_) + 1
        
        # متادیتا
        temp_meta = df.drop_duplicates('poi_idx').set_index('poi_idx')
        self.poi_meta = temp_meta[['lat', 'lon', 'cat_idx']].to_dict('index')

        # 5. ساخت توالی‌ها
        self.train_data, self.val_data, self.test_data = [], [], []
        print("🛤️ Splitting Trajectories...")
        
        for u, group in tqdm(df.groupby('user_id')):
            full_seq = group['poi_idx'].tolist()
            full_hours = group['hour'].tolist()
            
            if len(full_seq) < self.cfg.MIN_TRAJ_LENGTH: continue

            train_idx = int(len(full_seq) * 0.8)
            val_idx = int(len(full_seq) * 0.9)
            
            def make_samples(seq, hours):
                samples = []
                for i in range(1, len(seq)):
                    start = max(0, i - self.cfg.MAX_SEQ_LEN)
                    x_seq = seq[start:i]
                    x_hour = hours[start:i]
                    y = seq[i]
                    if len(x_seq) < 1: continue
                    samples.append({'poi_seq': x_seq, 'hour_seq': x_hour, 'target': y})
                return samples

            # Train
            self.train_data.extend(make_samples(full_seq[:train_idx], full_hours[:train_idx]))
            
            # Val & Test (با در نظر گرفتن تاریخچه)
            val_samples = make_samples(full_seq[:val_idx], full_hours[:val_idx])
            train_len = len(make_samples(full_seq[:train_idx], full_hours[:train_idx]))
            self.val_data.extend(val_samples[train_len:])
            
            test_samples = make_samples(full_seq, full_hours)
            val_len = len(val_samples)
            self.test_data.extend(test_samples[val_len:])
            
        self.save_to_cache()

    def save_to_cache(self):
        with open(self.cfg.CACHE_DATA_PATH, 'wb') as f:
            pickle.dump({
                'train': self.train_data, 'val': self.val_data, 'test': self.test_data,
                'num_pois': self.num_pois, 'num_cats': self.num_cats, 'poi_meta': self.poi_meta
            }, f)
            
    def load_from_cache(self):
        with open(self.cfg.CACHE_DATA_PATH, 'rb') as f:
            d = pickle.load(f)
            self.train_data, self.val_data, self.test_data = d['train'], d['val'], d['test']
            self.num_pois, self.num_cats, self.poi_meta = d['num_pois'], d['num_cats'], d['poi_meta']