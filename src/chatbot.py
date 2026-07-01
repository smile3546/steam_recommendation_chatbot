import os
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import List

# 定義結構化輸出的資料模型
class SearchIntent(BaseModel):
    possible_en_names: List[str] = Field(description="使用者提到的中文遊戲名、縮寫翻譯或轉換為對應的 Steam 英文遊戲名稱識別詞。若無明確名稱則留空。")
    tags: List[str] = Field(description="適合用來進行標籤檢索的英文特徵關鍵字，如 anime, rpg, action")

class SteamPulseChatbot:
    def __init__(self):
        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("找不到 GOOGLE_API_KEY，請確認環境變數配置。")
            
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash", 
            temperature=0.2
        )
        # 建立高效率的結構化輸出驅動器
        self.structured_llm = self.llm.with_structured_output(SearchIntent)

    def analyze_and_translate_input(self, user_input: str) -> dict:
        """使用結構化輸出，完美擺脫 json.loads 解析卡死的問題"""
        parse_prompt = f"""
        請分析使用者的遊戲需求或詢問，並將其轉化為對 Steam 原始英文資料庫進行模糊檢索的關鍵字。
        使用者輸入：{user_input}
        """
        try:
            # 直接返回 Pydantic 物件並轉換為 dict，速度極快且絕不報錯
            result = self.structured_llm.invoke(parse_prompt)
            return {
                "possible_en_names": [n.lower().strip() for n in result.possible_en_names],
                "tags": [t.lower().strip() for t in result.tags]
            }
        except Exception:
            return {"possible_en_names": [], "tags": ["action"]}

    def generate_recommendation_report(self, user_input: str, keywords: List[str], user_mood: str, context_str: str) -> str:
        """優化推理速度的融合 Prompt"""
        custom_prompt = f"""
        你是一位精通 Steam 數據生態的進階 AI 遊戲導航員。
        請根據推薦引擎檢索出的高匹配度數據，為使用者撰寫一份量身打造的繁體中文推薦報告。
        
        使用者特定需求：{user_input} (提取關鍵字: {keywords})
        使用者情緒標記：{user_mood}
        資料庫檢索到的高匹配且具社群基數的數據：
        {context_str}
        
        寫作規格指南（請嚴格遵守）：
        1. 強制列點格式：每一款被推薦的遊戲必須獨立成一個 Markdown 列表項目（使用 * 符號），並且【必須將遊戲名稱放在最前面並加粗】，格式為：`* **[遊戲名稱]**：[後面緊接介紹文字]`。
        2. 數據與口碑流暢融合：請拒絕任何「體驗帶入」、「社群實證」等僵硬小標題。直接在遊戲名稱後的介紹中，用一句話帶出好評數、負評數與口碑狀態，隨後立即銜接特色玩法描述（例如：『這款作品在 Steam 上以 X 筆好評與 Y 筆負評拿下了「普遍好評」的口碑，正是因為它完美的動漫風格與動作砍殺玩法，讓玩家能自訂角色並在虛擬世界中……』）。
        3. 情境感官描繪：將遊戲的標籤特徵（如動漫、動作、RPG）化為具體的畫面描述。
        4. 嚴格限制：一律使用繁體中文，且文字中不得包含任何變體字與符號。
        """
        response = self.llm.invoke(custom_prompt)
        return response.content