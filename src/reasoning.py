import pandas as pd
from src.config import EVAL_KEYWORDS, LLM_KEYWORDS, PRODUCTION_KEYWORDS, STRONG_RETRIEVAL_KEYWORDS

# Mapping dict to make the output reasons look understandable
DISPLAY_DICT = {
    "ab test": "A/B testing",
    "bm25": "BM25",
    "faiss": "FAISS",
    "llm": "LLMs",
    "rag": "RAG",
    "ndcg": "NDCG"
}

def get_hits(text, keywords, max_hits=3):
    if str(text) == "nan": 
        return []
        
    text = str(text).lower()
    found = []
    
    for kw in keywords:
        if kw.lower() in text and kw not in found:
            # Change name if it's in dict, else just use the keyword
            display_name = DISPLAY_DICT.get(kw.lower(), kw)
            found.append(display_name)
            
            if len(found) >= max_hits:
                break
                
    return found


def generate_reasons(df: pd.DataFrame) -> pd.DataFrame:
    reasons_list = []
    
    for index, row in df.iterrows():
        yoe = float(row["years_of_experience"])
        title = str(row["current_title"])
        
        if title == "nan" or title.strip() == "":
            title = "Engineer"
            
        comp = str(row.get("current_company", ""))
        loc = str(row.get("location", ""))
        history = str(row.get("career_text", ""))

        good_stuff = []
        bad_stuff = []

        # Find evidence hits
        retrieval_matches = get_hits(history, STRONG_RETRIEVAL_KEYWORDS, 3)
        eval_matches = get_hits(history, EVAL_KEYWORDS, 2)
        prod_matches = get_hits(history, PRODUCTION_KEYWORDS, 2)
        llm_matches = get_hits(history, LLM_KEYWORDS, 2)

        # Build fit statements
        if len(retrieval_matches) > 0:
            good_stuff.append(f"career shows {', '.join(retrieval_matches)}")
        elif float(row["retrieval_score"]) >= 0.45:
            good_stuff.append("has relevant search/matching experience")
        elif float(row["career_score"]) >= 0.85:
            good_stuff.append("title history aligns with ML engineering")

        if len(eval_matches) > 0:
            good_stuff.append(f"eval skills like {', '.join(eval_matches)}")
            
        if len(prod_matches) > 0:
            good_stuff.append(f"production experience ({', '.join(prod_matches)})")
            
        if float(row["product_company_bonus"]) > 0:
            good_stuff.append("product-company background")
            
        if len(llm_matches) > 0 and float(row["retrieval_score"]) >= 0.45:
            good_stuff.append(f"LLM exposure ({', '.join(llm_matches)})")
            
        if float(row["assessment_score"]) >= 0.75:
            good_stuff.append(f"Redrob score {int(row['assessment_score'] * 100)}/100")

        if float(row["behavior_score"]) >= 0.70:
            resp = int(row['response_rate'] * 100)
            intv = int(row['interview_completion'] * 100)
            good_stuff.append(f"{resp}% response rate and {intv}% interview rate")

        if float(row["location_score"]) >= 0.80 and loc != "nan":
            good_stuff.append(f"good location fit ({loc})")

        # Build concern statements
        if yoe < 5.0 or yoe > 9.0:
            bad_stuff.append("outside 5-9 YOE range")
        if float(row["stability_score"]) < 0.40:
            bad_stuff.append("short tenure history")
        if float(row["consulting_penalty"]) > 0:
            bad_stuff.append("mostly consulting background")
        if float(row["notice_period"]) > 90:
            bad_stuff.append(f"{int(row['notice_period'])}d notice period")
        if float(row["behavior_score"]) < 0.45:
            bad_stuff.append("low platform activity")

        # fallback if empty
        if len(good_stuff) == 0:
            good_stuff.append("adjacent engineering experience")

        comp_str = f" at {comp}" if comp != "nan" and comp != "" else ""
        
        # Just take top 4 reasons so it's not too long
        final_good = "; ".join(good_stuff[:4])
        sentence = f"{title} with {round(yoe, 1)} YOE{comp_str}. Fit: {final_good}."

        if len(bad_stuff) > 0:
            final_bad = "; ".join(bad_stuff[:2])
            sentence += f" Watchout: {final_bad}."

        reasons_list.append(sentence)

    df["reasoning"] = reasons_list
    return df