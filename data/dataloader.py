import pandas as pd
import numpy as np
import os
import pickle
from sklearn.preprocessing import LabelEncoder

# Hyper-parameters
MIN_POI_INTERACTIONS = 10
MIN_USER_CHECKINS = 10
MIN_TRAJ_LENGTH = 3

class CAGNN_DataLoader:
    def __init__(self, data_dir='data/raw', save_dir='data/processed'):
        self.data_dir = data_dir
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        
        # لیست فایل‌ها
        self.city_files = ['dataset_TSMC2014_NYC.txt', 'dataset_TSMC2014_TKY.txt']
        
        cache_path = os.path.join(save_dir, 'combined_data.pkl')
        
        # نکته: اگر می‌خواهید دوباره پردازش کنید، فایل کش قبلی را پاک کنید یا خط زیر را کامنت کنید
        if os.path.exists(cache_path):
            print(f"✅ Loading cached combined data from {cache_path}...")
            self.load_from_cache(cache_path)
        else:
            print(f"🔄 Processing raw data from {self.city_files}...")
            self.process_raw_data()
            self.save_to_cache(cache_path)
            
    def process_raw_data(self):
        df_list = []
        column_names = ['user_id', 'poi_id', 'cat_id', 'cat_name', 'lat', 'lon', 'offset', 'time']

        for file_name in self.city_files:
            file_path = os.path.join(self.data_dir, file_name)
            
            # هندل کردن پسوند csv/txt
            if not os.path.exists(file_path):
                alt_path = file_path.replace('.txt', '.csv')
                if os.path.exists(alt_path):
                    file_path = alt_path
                else:
                    print(f"⚠️ Warning: File {file_name} not found. Skipping.")
                    continue

            print(f"   -> Reading {file_name}...")
            try:
                # خواندن اجباری به صورت TSV و بدون هدر (طبق Readme)
                # encoding='latin-1' برای جلوگیری از خطای یونیکد در این دیتاست‌ها معمول است
                temp_df = pd.read_csv(file_path, sep='\t', header=None, encoding='latin-1')
                
                # بررسی تعداد ستون‌ها
                if len(temp_df.columns) == 8:
                    temp_df.columns = column_names
                else:
                    print(f"⚠️ Warning: {file_name} has {len(temp_df.columns)} columns instead of 8. Trying comma separator...")
                    # تلاش مجدد با کاما (شاید فایل دستکاری شده باشد)
                    temp_df = pd.read_csv(file_path, sep=',', header=None, encoding='latin-1')
                    if len(temp_df.columns) == 8:
                        temp_df.columns = column_names
                    else:
                        print(f"❌ Error: Could not parse {file_name}. Skipping this file.")
                        continue
                
                df_list.append(temp_df)
                
            except Exception as e:
                print(f"❌ Error reading {file_name}: {e}")
                continue

        if not df_list:
            raise ValueError("❌ No valid data loaded! Check your dataset files.")

        # ادغام
        print("   -> Concatenating files...")
        df = pd.concat(df_list, ignore_index=True)
        
        # اطمینان از وجود ستون time
        if 'time' not in df.columns:
            print("❌ Columns found:", df.columns)
            raise KeyError("'time' column missing. Data loading failed.")

        # تبدیل زمان
        print("   -> Converting timestamps...")
        df['time'] = pd.to_datetime(df['time'])
        
        print(f"📊 Total Raw Records: {len(df)}")

        # ---------------------------------------------------------
        # Filtering
        # ---------------------------------------------------------
        print("   -> Filtering Data...")
        poi_counts = df['poi_id'].value_counts()
        valid_pois = poi_counts[poi_counts >= MIN_POI_INTERACTIONS].index
        df = df[df['poi_id'].isin(valid_pois)]
        
        user_counts = df['user_id'].value_counts()
        valid_users = user_counts[user_counts >= MIN_USER_CHECKINS].index
        df = df[df['user_id'].isin(valid_users)]
        
        print(f"📊 After Filtering: {len(df)} records")
        
        # ---------------------------------------------------------
        # Encoding
        # ---------------------------------------------------------
        self.user_encoder = LabelEncoder()
        self.poi_encoder = LabelEncoder()
        self.cat_encoder = LabelEncoder()
        
        df['user_idx'] = self.user_encoder.fit_transform(df['user_id'])
        df['poi_idx'] = self.poi_encoder.fit_transform(df['poi_id'])
        df['cat_idx'] = self.cat_encoder.fit_transform(df['cat_id'])
        
        self.num_users = len(self.user_encoder.classes_)
        self.num_pois = len(self.poi_encoder.classes_)
        self.num_cats = len(self.cat_encoder.classes_)
        
        df['hour'] = df['time'].dt.hour
        
        # POI Features Map
        self.poi_features = df.drop_duplicates('poi_idx').set_index('poi_idx')[['cat_idx', 'lat', 'lon']].to_dict('index')
        
        # ---------------------------------------------------------
        # Trajectories
        # ---------------------------------------------------------
        print("   -> Building Trajectories...")
        df = df.sort_values(['user_idx', 'time'])
        df['date'] = df['time'].dt.date
        
        self.trajectories = []
        grouped = df.groupby(['user_idx', 'date'])
        
        for (u_id, _), group in grouped:
            if len(group) < MIN_TRAJ_LENGTH:
                continue
            
            traj = {
                'user': int(u_id),
                'poi_seq': group['poi_idx'].tolist(),
                'cat_seq': group['cat_idx'].tolist(),
                'hour_seq': group['hour'].tolist(),
                'lat_seq': group['lat'].tolist(),
                'lon_seq': group['lon'].tolist()
            }
            self.trajectories.append(traj)
            
        # Train/Test Split
        import random
        random.seed(42)
        random.shuffle(self.trajectories)
        
        split_idx = int(len(self.trajectories) * 0.9)
        self.train_data = self.trajectories[:split_idx]
        self.test_data = self.trajectories[split_idx:]
        
    def save_to_cache(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.__dict__, f)
        print(f"💾 Data saved to {path}")
            
    def load_from_cache(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.__dict__.update(data)

if __name__ == "__main__":
    loader = CAGNN_DataLoader()
    print(f"Total Users: {loader.num_users}")
    print(f"Total POIs: {loader.num_pois}")
    print(f"Total Trajectories: {len(loader.trajectories)}")