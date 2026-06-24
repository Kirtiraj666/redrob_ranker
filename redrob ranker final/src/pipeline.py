import pandas as pd
from src.config import PRUNING_TOP_K, FINAL_TOP_K
from src.loader import load_candidates
from src.candidate_scoring import generate_candidate_scoring
from src.semantic import run_semantic_ranking
from src.reasoning import generate_reasons

def execute_pipeline(jsonl_path: str, output_csv: str):
    print("Loading data...")
    df = load_candidates(jsonl_path)
    
    print("Running candidate_scoring...")
    df = generate_candidate_scoring(df)
    
    print(f"Filtering down to top {PRUNING_TOP_K}...")
    
    # HOW I PICKED THESE WEIGHTS:
    # I literally just read the JD and ranked their priorities.
    # Retrieval is the #1 thing they want, so it gets the biggest chunk (32%).
    # Production and career trajectory are next because the JD explicitly says "shippers over researchers".
    # The penalties are just massive negative numbers to guarantee bad fits drop out of the top 100.
    df["base_pruning_score"] = (
        (df["retrieval_score"] * 0.32) +
        (df["career_score"] * 0.14) +
        (df["production_score"] * 0.13) +
        (df["eval_score"] * 0.09) +
        (df["experience_score"] * 0.08) +
        (df["behavior_score"] * 0.08) +
        (df["product_company_bonus"] * 0.05) +
        (df["stability_score"] * 0.04) +
        (df["location_score"] * 0.03) +
        (df["assessment_score"] * 0.02) +
        (df["llm_score"] * 0.02) -
        (df["consulting_penalty"] * 0.08) -
        (df["notice_penalty"] * 0.04) -
        (df["title_chaser_penalty"] * 0.08) -
        (df["research_only_penalty"] * 0.10) -
        (df["cv_speech_penalty"] * 0.10) -
        (df["honeypot_score"] * 3.0)  # -3.0 mathematically destroys their score
    )
    
    # Just sort and slice the top chunk
    df_subset = df.sort_values(by="base_pruning_score", ascending=False).head(PRUNING_TOP_K).copy()
    
    print("Running semantic embeddings (this takes a while)...")
    df_subset = run_semantic_ranking(df_subset)
    
    print("Final scoring...")
    
    # Re-adjusted weights to include the new semantic score.
    # I dropped retrieval down a bit to make room for semantic (16%) but kept the overall logic the same.
    df_subset["score"] = (
        (df_subset["retrieval_score"] * 0.24) +
        (df_subset["semantic_score"] * 0.16) +
        (df_subset["career_score"] * 0.11) +
        (df_subset["production_score"] * 0.11) +
        (df_subset["eval_score"] * 0.08) +
        (df_subset["experience_score"] * 0.08) +
        (df_subset["behavior_score"] * 0.08) +
        (df_subset["stability_score"] * 0.04) +
        (df_subset["product_company_bonus"] * 0.05) +
        (df_subset["location_score"] * 0.03) +
        (df_subset["assessment_score"] * 0.02) +
        (df_subset["education_score"] * 0.01) +
        (df_subset["llm_score"] * 0.02) -
        (df_subset["consulting_penalty"] * 0.08) -
        (df_subset["notice_penalty"] * 0.04) -
        (df_subset["title_chaser_penalty"] * 0.07) -
        (df_subset["research_only_penalty"] * 0.10) -
        (df_subset["cv_speech_penalty"] * 0.10) -
        (df_subset["honeypot_score"] * 2.50)
    )
    
    print("Generating reasons and making CSV...")
    # Sort by final score, and use ID to break ties just in case
    df_final = df_subset.sort_values(by=["score", "candidate_id"], ascending=[False, True]).head(FINAL_TOP_K).copy()
    
    # simple rank 1 to 100
    df_final["rank"] = range(1, len(df_final) + 1)
    
    # sometimes penalties make scores go negative, let's just make sure it doesn't drop below 0
    df_final["score"] = df_final["score"].apply(lambda x: max(x, 0.0))
    
    df_final = generate_reasons(df_final)
    
    submission = df_final[["candidate_id", "rank", "score", "reasoning"]]
    
    # changed to standard float format instead of the fancy AI one
    submission.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"Done! Saved Top {FINAL_TOP_K} to {output_csv}")