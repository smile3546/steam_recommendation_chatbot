import streamlit as st
import pandas as pd
import os
import numpy as np
from dotenv import load_dotenv

# 導入獨立模組
from src.data_pipeline import SteamDataPipeline
from src.recommender import GameRecommender
from src.sentiment_analyzer import SteamSentimentAnalyzer
from src.chatbot import SteamPulseChatbot

st.set_page_config(page_title="steam遊戲推薦對話機器人", layout="wide")
load_dotenv()

@st.cache_resource
def init_system_modules():
    """初始化並快取所有獨立的後端服務"""
    if not os.path.exists("data/merged_games.csv"):
        st.error("檢測不到基礎資料，請先執行 python main.py pipeline")
        return None, None, None
        
    df = pd.read_csv("data/merged_games.csv", low_memory=False)
    
    recommender = GameRecommender(df)
    analyzer = SteamSentimentAnalyzer()
    chatbot = SteamPulseChatbot()
    
    return recommender, analyzer, chatbot

recommender, analyzer, chatbot = init_system_modules()

st.title("steam遊戲推薦對話機器人")
st.caption("steam_recommendation_chatbot")

if recommender and analyzer and chatbot:
    df_core = recommender.df

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "你好！請直接輸入你的遊玩偏好與需求。"}]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if user_input := st.chat_input("輸入遊玩偏好..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("正在幫您找尋適合您的遊戲..."):
                
                # 階段 1：透過 LLM 自動分析與翻譯使用者意圖
                analysis_result = chatbot.analyze_and_translate_input(user_input)
                search_names = analysis_result.get("possible_en_names", [])
                extracted_keywords = analysis_result.get("tags", [])

                # 確保檢索欄位皆為乾淨的字串型態
                df_core['genres'] = df_core['genres'].fillna('').astype(str)
                df_core['tags'] = df_core['tags'].fillna('').astype(str)
                df_core['real_name'] = df_core['real_name'].fillna('').astype(str)

                recs = []
                
                # ------------------------------------------------------------
                # 【優化機制】根據翻譯後的英文遊戲名稱，直接在資料庫內進行動態模糊搜尋
                # ------------------------------------------------------------
                if search_names:
                    name_mask = np.zeros(len(df_core), dtype=bool)
                    for target_name in search_names:
                        # 核心模糊比對：只要資料庫的遊戲名包含翻譯出來的英文片語即可
                        name_mask |= df_core['real_name'].str.lower().str.contains(target_name, na=False, regex=False)
                    
                    name_indices = np.where(name_mask)[0]
                    if len(name_indices) > 0:
                        # 撈出匹配名稱的遊戲，並依好評率與評論基數排序
                        name_filtered_df = df_core.iloc[name_indices]
                        top_name_indices = name_filtered_df.sort_values(
                            by=['sentiment_score', 'total_reviews'], 
                            ascending=[False, False]
                        ).index[:3]
                        
                        for idx in top_name_indices:
                            game_info = df_core.iloc[idx]
                            recs.append({
                                "name": game_info['real_name'],
                                "genres": game_info['genres'],
                                "tags": game_info['tags'],
                                "positive": int(game_info[recommender.pos_col]),
                                "negative": int(game_info[recommender.neg_col]),
                                "sentiment_score": float(game_info['sentiment_score'])
                            })

                # ------------------------------------------------------------
                # 備援機制：如果名稱沒有命中，或是命中不足 3 款，則改由標籤特徵進行檢索
                # ------------------------------------------------------------
                if len(recs) < 3 and extracted_keywords:
                    match_counts = np.zeros(len(df_core))
                    
                    for kw in extracted_keywords:
                        in_genres = df_core['genres'].str.lower().str.contains(kw, na=False, regex=False).astype(int)
                        in_tags = df_core['tags'].str.lower().str.contains(kw, na=False, regex=False).astype(int)
                        match_counts += np.maximum(in_genres, in_tags)
                        
                    # 標籤檢索過濾：確保社群熱度基數大於 1000 筆評論
                    valid_mask = (match_counts > 0) & (df_core['total_reviews'] > 1000)
                    valid_indices = np.where(valid_mask)[0]
                    
                    if len(valid_indices) > 0:
                        max_match = match_counts[valid_mask].max()
                        match_scores = match_counts / (max_match if max_match > 0 else 1)
                        
                        log_reviews = np.log1p(df_core['total_reviews'])
                        popularity_scores = log_reviews / log_reviews.max()
                        
                        final_scores = (match_scores * 0.5) + (df_core['sentiment_score'] * 0.3) + (popularity_scores * 0.2)
                        ranked_indices = valid_indices[np.argsort(final_scores[valid_indices])[::-1]]
                        
                        for idx in ranked_indices:
                            game_info = df_core.iloc[idx]
                            if game_info['real_name'] not in [r['name'] for r in recs]:
                                recs.append({
                                    "name": game_info['real_name'],
                                    "genres": game_info['genres'],
                                    "tags": game_info['tags'],
                                    "positive": int(game_info[recommender.pos_col]),
                                    "negative": int(game_info[recommender.neg_col]),
                                    "sentiment_score": float(game_info['sentiment_score'])
                                })
                            if len(recs) >= 3:
                                break

                recs = recs[:3]

                # ------------------------------------------------------------
                # 階段 3：上下文組裝與語言模型回應
                # ------------------------------------------------------------
                if not recs:
                    reply = f"在系統資料庫中未檢索到與「{user_input}」翻譯特徵相符的 Steam 遊戲。請確認資料庫是否已下載完整，或嘗試換一種描述。"
                else:
                    context_str = ""
                    for r in recs:
                        reputation = analyzer.calculate_reputation(r['positive'], r['negative'])
                        context_str += f"- 遊戲: {r['name']}, 類型: {r['genres']}, 核心標籤: {r['tags'][:100]}..., 口碑: {reputation['status']}, {reputation['ratio_text']}\n"
                    
                    user_mood = analyzer.analyze_input_sentiment(user_input)
                    
                    reply = chatbot.generate_recommendation_report(
                        user_input=user_input,
                        keywords=extracted_keywords,
                        user_mood=user_mood,
                        context_str=context_str
                    )
                
                st.write(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})