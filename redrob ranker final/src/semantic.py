import os
import pandas as pd
import torch
from src.config import TARGET_JD, FALLBACK_TERMS 
from sentence_transformers import SentenceTransformer

#min-max scaling to keep scores between 0 and 1
def normalize_scores(scores):
    min_val = min(scores)
    max_val = max(scores)
    
    # Catch divide by zero if everything scores the exact same
    if max_val == min_val:
        return [0.5 for _ in scores] 
        
    return [(s - min_val) / (max_val - min_val) for s in scores]

def fallback_scorer(df):
    print("Using word matching fallback because model didn't load...")
    
    terms = [t.lower() for t in FALLBACK_TERMS]
    scores = []
    
    for index, row in df.iterrows():
        # ssmash text together
        text = str(row.get("current_title", "")) + " " + \
               str(row.get("headline", "")) + " " + \
               str(row.get("career_text", ""))
        text = text.lower()
        
        hits = 0
        for t in terms:
            if t in text:
                hits += 1
                
        # 14 is just a random max i picked to cap it
        score = min(hits / 14.0, 1.0)
        scores.append(score)
        
    df["semantic_score"] = normalize_scores(scores)
    return df

def run_semantic_ranking(df_subset: pd.DataFrame) -> pd.DataFrame:
    # Force offline mode so it doesn't try to download the model from huggingface
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    
    try:
        model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    except Exception as e:
        print(f"Model failed to load: {e}")
        return fallback_scorer(df_subset)
        
    texts = []
    for index, row in df_subset.iterrows():
        t = str(row["current_title"]) + ". " + str(row["headline"]) + ". " + str(row["career_text"])
        t = t.replace("nan", "")
        texts.append(t)
        
    print("Running model.encode")
    jd_emb = model.encode(TARGET_JD, convert_to_tensor=True)
    
    # Removed the batch size parameter, letting it default
    cand_embs = model.encode(texts, convert_to_tensor=True, show_progress_bar=True)
    
    # Calc cosine similarity
    cos_scores = torch.nn.functional.cosine_similarity(jd_emb, cand_embs)
    
    # back to standard python list
    raw_scores = cos_scores.tolist()
    
    df_subset["semantic_score"] = normalize_scores(raw_scores)
    return df_subset