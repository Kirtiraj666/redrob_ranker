import re
import numpy as np
import pandas as pd

from src.config import (
    AI_SKILL_KEYWORDS,
    COMPANY_FOUNDED_YEAR,
    CONSULTING_COMPANIES,
    CONSULTING_INDUSTRIES,
    CV_SPEECH_ROBOTICS_KEYWORDS,
    EVAL_KEYWORDS,
    HIGH_VALUE_ROLES,
    LLM_KEYWORDS,
    MEDIUM_RETRIEVAL_KEYWORDS,
    MID_VALUE_ROLES,
    NON_TECH_ROLES,
    PRODUCT_COMPANIES,
    PRODUCT_INDUSTRIES,
    PRODUCTION_KEYWORDS,
    SENIORITY_TRAP_TITLES,
    STRONG_RETRIEVAL_KEYWORDS,
    TIER1_LOCATION_TERMS,
)


def build_regex(terms):
    escaped = [re.escape(term) for term in terms]
    # SO that longer terms match first
    escaped.sort(key=len, reverse=True)
    return re.compile(r'\b(' + '|'.join(escaped) + r')\b', re.IGNORECASE)

STRONG_RETRIEVAL_RE = build_regex(STRONG_RETRIEVAL_KEYWORDS)
MEDIUM_RETRIEVAL_RE = build_regex(MEDIUM_RETRIEVAL_KEYWORDS)
EVAL_RE = build_regex(EVAL_KEYWORDS)
PRODUCTION_RE = build_regex(PRODUCTION_KEYWORDS)
LLM_RE = build_regex(LLM_KEYWORDS)
HIGH_ROLE_RE = build_regex(HIGH_VALUE_ROLES)
MID_ROLE_RE = build_regex(MID_VALUE_ROLES)
NON_TECH_ROLE_RE = build_regex(NON_TECH_ROLES)
SENIORITY_RE = build_regex(SENIORITY_TRAP_TITLES)
PRODUCT_COMPANY_RE = build_regex(PRODUCT_COMPANIES)
CONSULTING_COMPANY_RE = build_regex(CONSULTING_COMPANIES)
PRODUCT_INDUSTRY_RE = build_regex(PRODUCT_INDUSTRIES)
CONSULTING_INDUSTRY_RE = build_regex(CONSULTING_INDUSTRIES)
LOCATION_RE = build_regex(TIER1_LOCATION_TERMS)
CV_SPEECH_RE = build_regex(CV_SPEECH_ROBOTICS_KEYWORDS)
AI_SKILL_RE = build_regex(AI_SKILL_KEYWORDS)

RESEARCH_ONLY_RE = build_regex([
    "research scientist", "researcher", "postdoc", 
    "post-doctoral", "academic lab", "publication", "paper"
])

LANGCHAIN_DEMO_RE = build_regex([
    "langchain tutorial", "llm demo", "openai wrapper", 
    "prompt engineering demo", "chatbot demo"
])

def extract_ai_skill_features(skills_list):
    aiCount = 0
    advancedCount = 0
    zeroDurationCount = 0

    if not isinstance(skills_list, list):
        return 0, 0, 0

    for s in skills_list:
        name = str(s.get("name", "")).lower()
        prof = str(s.get("proficiency", "")).lower()
        duration = int(s.get("duration_months", 0) or 0)

        if AI_SKILL_RE.search(name):
            aiCount += 1
            if prof in ["advanced", "expert"]:
                advancedCount += 1
            if duration <= 0:
                zeroDurationCount += 1

    return aiCount, advancedCount, zeroDurationCount

def count_unique_matches(text, pattern):
    if not isinstance(text, str) or not text:
        return 0
    # use set to avoid counting same buzzword 10 times
    matches = set([m.group(0).lower() for m in pattern.finditer(text)])
    return len(matches)

def has_match(text, pattern):
    if not isinstance(text, str): return False
    return bool(pattern.search(text))

def check_company_age_violation(row):
    # wrong carrier claim check
    pairs = row.get("company_duration_pairs", [])
    if not isinstance(pairs, list):
        return False

    for compName, duration in pairs:
        compName = str(compName).lower()
        for known_comp, founded_yr in COMPANY_FOUNDED_YEAR.items():
            if known_comp in compName:
                max_months = (2026 - founded_yr + 1) * 12
                if duration > max_months + 6: #6 buffer
                    return True
    return False

def generate_candidate_scoring(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
   
    skill_stats = df["skills_raw"].apply(extract_ai_skill_features)
    df["ai_skill_count"] = skill_stats.apply(lambda x: x[0])
    df["advanced_ai_skill_count"] = skill_stats.apply(lambda x: x[1])
    df["zero_duration_ai_skills"] = skill_stats.apply(lambda x: x[2])
    
    career_text = df["career_text"].fillna("")
    role_text = df["current_title"].fillna("").str.lower() + " " + df["career_titles"].fillna("")
    profile_skill_text = df["profile_text"].fillna("") + " " + df["skills_text"].fillna("")

    #  actual evidence check
    df["strong_retrieval_terms"] = career_text.apply(lambda x: count_unique_matches(x, STRONG_RETRIEVAL_RE))
    df["medium_retrieval_terms"] = career_text.apply(lambda x: count_unique_matches(x, MEDIUM_RETRIEVAL_RE))
    df["eval_terms"] = career_text.apply(lambda x: count_unique_matches(x, EVAL_RE))
    df["production_terms"] = career_text.apply(lambda x: count_unique_matches(x, PRODUCTION_RE))
    df["llm_terms"] = career_text.apply(lambda x: count_unique_matches(x, LLM_RE))

    retrievalRaw = (df["strong_retrieval_terms"] * 3.0) + (df["medium_retrieval_terms"] * 1.4) + (df["eval_terms"] * 0.8)
    df["retrieval_score"] = np.clip(retrievalRaw / 10.0, 0.0, 1.0)
    df["eval_score"] = np.clip(df["eval_terms"] / 3.0, 0.0, 1.0)
    df["production_score"] = np.clip(df["production_terms"] / 5.0, 0.0, 1.0)
    df["llm_score"] = np.clip(df["llm_terms"] / 4.0, 0.0, 1.0)

    # title trajectory
    is_high_role = role_text.apply(lambda x: has_match(x, HIGH_ROLE_RE))
    is_mid_role = role_text.apply(lambda x: has_match(x, MID_ROLE_RE))
    is_non_tech = role_text.apply(lambda x: has_match(x, NON_TECH_ROLE_RE))

    df["career_score"] = np.where(is_non_tech, 0.0,
                         np.where(is_high_role, 1.0,
                         np.where(is_mid_role & (df["retrieval_score"] >= 0.45), 0.85,
                         np.where(is_mid_role, 0.55,
                         np.where(df["retrieval_score"] >= 0.60, 0.75, 0.10)))))

    #availability
    recent_score = np.where(df["days_since_active"] <= 30, 1.0,
                   np.where(df["days_since_active"] <= 90, 0.75,
                   np.where(df["days_since_active"] <= 180, 0.45, 0.10)))
                   
    speed_score = np.where(df["avg_response_time_hours"] <= 24, 1.0,
                  np.where(df["avg_response_time_hours"] <= 48, 0.75,
                  np.where(df["avg_response_time_hours"] <= 72, 0.50, 0.20)))
                  
    notice_score = np.where(df["notice_period"] <= 30, 1.0,
                   np.where(df["notice_period"] <= 60, 0.65,
                   np.where(df["notice_period"] <= 90, 0.40, 0.15)))

    github_score = np.clip(df["github_score"], 0, 100) / 100.0
    verified_score = (df["verified_email"].astype(float) + df["verified_phone"].astype(float) + df["linkedin_connected"].astype(float)) / 3.0
    
    # Log normalized demand metrics so highly viewed profiles don't break the math
    demand_parts = []
    for col in ["saved_by_recruiters_30d", "profile_views_30d", "search_appearance_30d"]:
        max_val = max(df[col].max(), 1.0)
        demand_parts.append(np.log1p(df[col]) / np.log1p(max_val))
    demand_score = sum(demand_parts) / len(demand_parts)

    df["behavior_score"] = np.clip(
        (df["response_rate"] * 0.25) +
        (df["interview_completion"] * 0.18) +
        (recent_score * 0.15) +
        (df["open_to_work"].astype(float) * 0.08) +
        (notice_score * 0.10) +
        (speed_score * 0.06) +
        (github_score * 0.06) +
        (demand_score * 0.07) +
        ((df["profile_completeness"] / 100.0) * 0.03) +
        (verified_score * 0.02), 0.0, 1.0
    )

    # exp 5-9 years peaking around 7
    yoe = df["years_of_experience"].astype(float)
    gaussian = np.exp(-0.5 * ((yoe - 7.0) / 2.3) ** 2)
    df["experience_score"] = np.where((yoe < 3.0) | (yoe > 15.0), gaussian * 0.25, gaussian)

    # Company and stability logic
    has_product_comp = df["all_companies"].fillna("").apply(lambda x: has_match(x, PRODUCT_COMPANY_RE))
    has_product_ind = df["all_industries"].fillna("").apply(lambda x: has_match(x, PRODUCT_INDUSTRY_RE))
    has_consulting_comp = df["all_companies"].fillna("").apply(lambda x: has_match(x, CONSULTING_COMPANY_RE))
    has_consulting_ind = df["all_industries"].fillna("").apply(lambda x: has_match(x, CONSULTING_INDUSTRY_RE))

    df["product_company_bonus"] = (has_product_comp | has_product_ind).astype(float)
    df["consulting_penalty"] = ((has_consulting_comp | has_consulting_ind) & (df["product_company_bonus"] == 0)).astype(float)
    df["notice_penalty"] = (df["notice_period"] > 90).astype(float)

    avg_tenure = df["avg_tenure_months"].astype(float)
    roleCount = df["role_count"].astype(float)
    
    df["stability_score"] = np.where(roleCount <= 2, 0.85,
                            np.where((avg_tenure >= 24) & (df["short_tenure_count"] <= 1), 1.0,
                            np.where(avg_tenure >= 18, 0.70,
                            np.where(avg_tenure >= 12, 0.35, 0.10))))

    # removing title chasers
    is_senior = role_text.apply(lambda x: has_match(x, SENIORITY_RE))
    df["title_chaser_penalty"] = ((roleCount >= 4) & is_senior & ((avg_tenure < 18) | (df["short_tenure_count"] >= 3))).astype(float)

    loc_blob = df["location"].fillna("").str.lower() + " " + df["country"].fillna("").str.lower()
    in_india = df["country"].fillna("").str.lower().str.contains("india", regex=False)
    in_tier1 = loc_blob.apply(lambda x: has_match(x, LOCATION_RE))
    
    df["location_score"] = np.where(in_india & in_tier1, 1.0,
                           np.where(in_india & df["relocate"].astype(bool), 0.80,
                           np.where(in_india, 0.55,
                           np.where(df["relocate"].astype(bool), 0.35, 0.15))))

    df["education_score"] = np.where(df["education_tiers"].str.contains("tier_1", na=False), 1.0,
                            np.where(df["education_tiers"].str.contains("tier_2", na=False), 0.50, 0.0))

    # rejected pure researchers and framework wrappers 
    is_research = (role_text.apply(lambda x: has_match(x, RESEARCH_ONLY_RE)) | 
                   career_text.apply(lambda x: has_match(x, RESEARCH_ONLY_RE)))
    df["research_only_penalty"] = (is_research & (df["production_score"] < 0.40)).astype(float)

    is_cv_speech = profile_skill_text.apply(lambda x: count_unique_matches(x, CV_SPEECH_RE) >= 2)
    df["cv_speech_penalty"] = (is_cv_speech & (df["retrieval_score"] < 0.25) & (df["career_score"] < 0.85)).astype(float)

    # Honeypot 
    trap_fake_skills = (df["advanced_ai_skill_count"] >= 5) & (df["zero_duration_ai_skills"] >= 3)
    trap_keyword_stuff = (df["ai_skill_count"] >= 6) & (df["retrieval_score"] < 0.20) & (df["production_score"] < 0.30)
    trap_non_tech = is_non_tech & (df["ai_skill_count"] >= 4) & (df["retrieval_score"] < 0.35)
    trap_fake_senior = (yoe < 2.5) & is_senior
    trap_time_travel = (yoe > 0) & (df["max_role_duration_months"] > ((yoe * 12) + 15))
    
    # Catch students checking company founded dates
    trap_company_age = df.apply(check_company_age_violation, axis=1)
    trap_langchain = career_text.apply(lambda x: has_match(x, LANGCHAIN_DEMO_RE)) & (df["retrieval_score"] < 0.25)
    trap_only_skills = profile_skill_text.apply(lambda x: count_unique_matches(x, AI_SKILL_RE) >= 7) & (df["retrieval_score"] < 0.20)

    df["honeypot_score"] = (trap_fake_skills | trap_keyword_stuff | trap_non_tech | 
                            trap_fake_senior | trap_time_travel | trap_company_age | 
                            trap_langchain | trap_only_skills).astype(float)

    return df