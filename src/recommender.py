import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any

class GameRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._prepare_data()
        self._build_vectorizer()

    def _prepare_data(self):
        """修正欄位錯格問題：原本的 appid 欄位才是真正的遊戲名稱，name 是日期"""
        # 進行欄位內容修復
        self.df['real_name'] = self.df['appid'].fillna('Unknown Game').astype(str).str.strip()
        self.df['genres'] = self.df['genres'].fillna('').astype(str)
        
        # 識別好評與負評欄位
        self.pos_col = 'positive' if 'positive' in self.df.columns else 'positive_reviews'
        self.neg_col = 'negative' if 'negative' in self.df.columns else 'negative_reviews'
        
        self.df[self.pos_col] = pd.to_numeric(self.df[self.pos_col], errors='coerce').fillna(0).astype(int)
        self.df[self.neg_col] = pd.to_numeric(self.df[self.neg_col], errors='coerce').fillna(0).astype(int)
        
        # 計算總評論與好評率
        self.df['total_reviews'] = self.df[self.pos_col] + self.df[self.neg_col]
        self.df['sentiment_score'] = self.df[self.pos_col] / self.df['total_reviews'].replace(0, 1)
        
        # 建立全小寫的名稱映射索引
        self.indices = pd.Series(self.df.index, index=self.df['real_name'].str.lower()).to_dict()

    def _build_vectorizer(self):
        """建立 TF-IDF 矩陣"""
        self.tfidf = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b')
        self.tfidf_matrix = self.tfidf.fit_transform(self.df['genres'])

    def get_all_game_names(self) -> List[str]:
        """回傳資料庫中所有合法的遊戲名稱（依熱門度排序）"""
        valid_df = self.df[
            (self.df['real_name'] != '') & 
            (self.df['real_name'] != 'nan') & 
            (self.df['total_reviews'] > 0)
        ]
        return valid_df.sort_values(by='total_reviews', ascending=False)['real_name'].tolist()

    def get_recommendations(self, game_name: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """輸入基準遊戲名稱，獲取相似與高品質遊戲清單"""
        game_name_lower = game_name.lower().strip()
        if game_name_lower not in self.indices:
            return []
            
        idx = self.indices[game_name_lower]
        target_vector = self.tfidf_matrix[idx]
        sim_scores = cosine_similarity(target_vector, self.tfidf_matrix).flatten()
        
        top_tier_bonus = self.df['is_top_tier'].astype(float) * 1.0 if 'is_top_tier' in self.df.columns else 0.0
        final_scores = (sim_scores * 0.5) + (self.df['sentiment_score'] * 0.4) + (top_tier_bonus * 0.1)

        ranked_indices = np.argsort(final_scores)[::-1]
        
        recommendations = []
        for i in ranked_indices:
            if i == idx:
                continue
            if len(recommendations) >= top_n:
                break
                
            game_info = self.df.iloc[i]
            recommendations.append({
                "name": game_info['real_name'],
                "genres": game_info['genres'],
                "positive": int(game_info[self.pos_col]),
                "negative": int(game_info[self.neg_col]),
                "sentiment_score": round(float(game_info['sentiment_score']), 4),
                "match_score": round(float(final_scores[i]), 4)
            })
            
        return recommendations