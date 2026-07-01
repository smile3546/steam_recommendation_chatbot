from textblob import TextBlob
from typing import Dict, Any

class SteamSentimentAnalyzer:
    def __init__(self):
        pass

    def calculate_reputation(self, positive: int, negative: int) -> Dict[str, Any]:
        """根據好評與負評數量，計算口碑核心指標"""
        total = positive + negative
        if total == 0:
            return {"score": 0.5, "status": "資料不足", "label": "灰色地帶"}
        
        score = positive / total
        
        if score >= 0.85:
            status = "極度好評"
            label = "強力推薦"
        elif score >= 0.70:
            status = "普遍好評"
            label = "值得一試"
        elif score >= 0.40:
            status = "褒貶不一"
            label = "謹慎觀望"
        else:
            status = "壓倒性負評"
            label = "雷區避讓"
            
        return {
            "score": round(score, 4),
            "status": status,
            "label": label,
            "ratio_text": f"好評: {positive} | 負評: {negative}"
        }

    def analyze_input_sentiment(self, text: str) -> str:
        """應用 NLP TextBlob 分析使用者輸入文字的情緒傾向"""
        analysis = TextBlob(text)
        if analysis.sentiment.polarity > 0.1:
            return "積極/期待"
        elif analysis.sentiment.polarity < -0.1:
            return "焦慮/不滿"
        else:
            return "平靜/客觀"