import json
import re
from datetime import date
import pandas as pd
from tqdm import tqdm

TODAY = date.today()

AI_SKILL_RE = re.compile(
    r"\b(ai|machine learning|ml|deep learning|nlp|llm|rag|"
    r"computer vision|speech|fine-tuning|transformer)\b", 
    re.IGNORECASE
)

def to_num(val, fallback=0):
    try:
        return int(float(val)) if isinstance(fallback, int) else float(val)
    except (TypeError, ValueError, AttributeError):
        return fallback

def calc_days_since(date_str):
    if not date_str:
        return 999
    try:
        parsed = date.fromisoformat(str(date_str)[:10])
        return max((TODAY - parsed).days, 0)
    except ValueError:
        return 999


def load_candidates(jsonl_path):
    records = []
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Parsing JSONL"):
            if not line.strip(): 
                continue
            c = json.loads(line)
            
            p = c.get("profile") or {}
            signals = c.get("redrob_signals") or {}
            history = c.get("career_history") or []
            skills = c.get("skills") or []
            education = c.get("education") or []
            assessments = signals.get("skill_assessment_scores") or {}
            
            career_titles = [h.get("title", "") for h in history if h.get("title")]
            career_texts = []
            companies = [p.get("current_company", "")]
            industries = [p.get("current_industry", "")]
            durations = []
            company_duration_pairs = []
            
           
            currentRoleDuration = 0

            for h in history:
                title = h.get("title", "") or ""
                desc = h.get("description", "") or ""
                company = h.get("company", "") or ""
                industry = h.get("industry", "") or ""
                duration = to_num(h.get("duration_months"), fallback=0)

                if title or desc:
                    career_texts.append(f"{title} {desc}")
                if company:
                    companies.append(company)
                    company_duration_pairs.append((company.lower(), duration))
                if industry:
                    industries.append(industry)
                    
                durations.append(duration)
                if h.get("is_current"):
                    currentRoleDuration = duration

            skills_list = [s.get("name", "") for s in skills if s.get("name")]
            edu_parts = []
            edu_tiers = []

            for e in education:
                inst = e.get("institution", "")
                deg = e.get("degree", "")
                field = e.get("field_of_study", "")
                edu_parts.append(f"{inst} {deg} {field}")
                if e.get("tier"):
                    edu_tiers.append(e.get("tier"))

          
            relevant_scores = []
            for name, score in assessments.items():
                name_lower = str(name).lower()
                if any(t in name_lower for t in ("python", "machine learning", "ml", "nlp", "search", "ranking", "recsys", "embedding", "llm")):
                    relevant_scores.append(to_num(score, fallback=0.0))
                    
            assessment_score = (max(relevant_scores, default=0.0) / 100.0) if relevant_scores else 0.0

            yoe = to_num(p.get("years_of_experience"), fallback=0.0)
            total_history_months = sum(durations)
            role_count = len(durations)
            avg_tenure_months = (total_history_months / role_count) if role_count else (yoe * 12)
            
            
            shortTenureCount = sum(1 for d in durations if 0 < d < 18)
            
            max_role_duration_months = max(durations, default=0)
            currentRoleDuration = currentRoleDuration or (durations[0] if durations else 0)
            
            salary = signals.get("expected_salary_range_inr_lpa") or {}
            
            profile_text = f"{p.get('current_title', '')} {p.get('headline', '')} {p.get('summary', '')}".lower()
            career_text = " ".join(career_texts).lower()
            
            records.append({
                "candidate_id": c.get("candidate_id"),
                "current_title": p.get("current_title", ""),
                "headline": p.get("headline", ""),
                "summary": p.get("summary", ""),
                "years_of_experience": yoe,
                "current_company": p.get("current_company", ""),
                "industry": p.get("current_industry", ""),
                "location": p.get("location", ""),
                "country": p.get("country", ""),
                "profile_text": profile_text,
                "career_titles": " | ".join(career_titles).lower(),
                "career_text": career_text,
                "semantic_text": f"{profile_text} {career_text}",
                "all_companies": " | ".join(companies).lower(),
                "all_industries": " | ".join(industries).lower(),
                "skills_text": " ".join(skills_list).lower(),
                "skill_count": len(skills),
                "education_text": " ".join(edu_parts).lower(),
                "education_tiers": " ".join(edu_tiers).lower(),
                "assessment_score": assessment_score,
                "role_count": role_count,
                "avg_tenure_months": avg_tenure_months,
                "short_tenure_count": shortTenureCount,  # <-- mapped back safely for Pandas
                "skills_raw": skills,
                "max_role_duration_months": max_role_duration_months,
                "current_role_duration_months": currentRoleDuration,
                "total_history_months": total_history_months,
                "company_duration_pairs": company_duration_pairs,
                "profile_completeness": to_num(signals.get("profile_completeness_score"), fallback=0.0),
                "days_since_active": calc_days_since(signals.get("last_active_date")),
                "profile_views_30d": to_num(signals.get("profile_views_received_30d"), fallback=0),
                "applications_30d": to_num(signals.get("applications_submitted_30d"), fallback=0),
                "response_rate": to_num(signals.get("recruiter_response_rate"), fallback=1.0),
                "avg_response_time_hours": to_num(signals.get("avg_response_time_hours"), fallback=999.0),
                "connection_count": to_num(signals.get("connection_count"), fallback=0),
                "endorsements_received": to_num(signals.get("endorsements_received"), fallback=0),
                "github_score": to_num(signals.get("github_activity_score"), fallback=-1.0),
                "search_appearance_30d": to_num(signals.get("search_appearance_30d"), fallback=0),
                "saved_by_recruiters_30d": to_num(signals.get("saved_by_recruiters_30d"), fallback=0),
                "interview_completion": to_num(signals.get("interview_completion_rate"), fallback=1.0),
                "offer_acceptance_rate": to_num(signals.get("offer_acceptance_rate"), fallback=-1.0),
                "verified_email": bool(signals.get("verified_email", False)),
                "verified_phone": bool(signals.get("verified_phone", False)),
                "linkedin_connected": bool(signals.get("linkedin_connected", False)),
                "open_to_work": signals.get("open_to_work_flag", False),
                "notice_period": to_num(signals.get("notice_period_days"), fallback=90),
                "relocate": bool(signals.get("willing_to_relocate", False)),
                "preferred_work_mode": signals.get("preferred_work_mode", ""),
                "salary_min_lpa": to_num(salary.get("min"), fallback=0.0),
                "salary_max_lpa": to_num(salary.get("max"), fallback=0.0),
            })
            
    return pd.DataFrame(records)