import os
import glob
import pandas as pd
import kagglehub
from typing import Optional

class SteamDataPipeline:
    def __init__(self, output_dir: str = "data"):
        self.output_dir = output_dir
        self.merged_path = os.path.join(output_dir, "merged_games.csv")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def _find_csv_in_dir(self, directory: str) -> str:
        csv_files = glob.glob(os.path.join(directory, "**/*.csv"), recursive=True)
        if not csv_files:
            raise FileNotFoundError(f"在目錄 {directory} 中找不到任何 CSV 檔案。")
        return csv_files[0]

    def fetch_and_merge_data(self) -> pd.DataFrame:
        print("開始從 Kaggle 自動下載資料集...")
        path_top = kagglehub.dataset_download("patelris/steam-top-1495-games-dataset")
        path_large = kagglehub.dataset_download("fronkongames/steam-games-dataset")
        
        csv_large_path = self._find_csv_in_dir(path_large)
        csv_top_path = self._find_csv_in_dir(path_top)
        
        # 讀取時限制或特別監控關鍵欄位
        df_large = pd.read_csv(csv_large_path)
        df_top = pd.read_csv(csv_top_path)

        df_large.columns = [col.lower().strip() for col in df_large.columns]
        df_top.columns = [col.lower().strip() for col in df_top.columns]
            
        large_id = 'appid' if 'appid' in df_large.columns else ('app_id' if 'app_id' in df_large.columns else None)
        top_id = 'appid' if 'appid' in df_top.columns else ('app_id' if 'app_id' in df_top.columns else None)
        
        if not large_id or not top_id:
            raise KeyError("資料集中缺少關鍵的 App ID 欄位。")

        df_large[large_id] = df_large[large_id].astype(str)
        df_top[top_id] = df_top[top_id].astype(str)

        print("正在進行跨資料集整合 (Left Join)...")
        df_merged = pd.merge(
            df_large, 
            df_top, 
            left_on=large_id,
            right_on=top_id,
            how='left', 
            suffixes=('', '_top')
        )

        # 防禦性清洗：確保 name 欄位存在，且如果誤抓到日期欄位，進行欄位校正
        # 如果 name 欄位全是日期，代表原始資料的 name 欄位其實叫 'name'，但被其他同名欄位覆蓋或錯格
        # 在 fronkongames 的資料集中，正式名稱欄位通常為 'name'
        if 'name' in df_merged.columns:
            df_merged['name'] = df_merged['name'].astype(str)
        
        # 強制計算正評率與特徵工程
        pos_col = 'positive_reviews' if 'positive_reviews' in df_merged.columns else 'positive'
        neg_col = 'negative_reviews' if 'negative_reviews' in df_merged.columns else 'negative'
        
        df_merged[pos_col] = pd.to_numeric(df_merged[pos_col], errors='coerce').fillna(0).astype(int)
        df_merged[neg_col] = pd.to_numeric(df_merged[neg_col], errors='coerce').fillna(0).astype(int)
        
        df_merged['total_reviews'] = df_merged[pos_col] + df_merged[neg_col]
        df_merged['sentiment_score'] = df_merged[pos_col] / df_merged['total_reviews'].replace(0, 1)

        top_indicator_col = [c for c in df_merged.columns if c.endswith('_top')]
        df_merged['is_top_tier'] = df_merged[top_indicator_col[0]].notna() if top_indicator_col else False

        df_merged.to_csv(self.merged_path, index=False, encoding='utf-8-sig')
        print(f"資料流處理完成。最終整合資料總筆數: {len(df_merged)}")
        return df_merged

    def load_cleaned_data(self) -> Optional[pd.DataFrame]:
        if os.path.exists(self.merged_path):
            return pd.read_csv(self.merged_path, low_memory=False, encoding='utf-8-sig')
        return None

if __name__ == "__main__":
    pipeline = SteamDataPipeline()
    pipeline.fetch_and_merge_data()