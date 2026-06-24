HIGH_VALUE_ROLES = [
    "search engineer", "ranking engineer", "recommendation systems engineer",
    "recommender systems engineer", "recsys engineer", "machine learning engineer",
    "ml engineer", "nlp engineer", "ai engineer", "applied ml engineer"
]

MID_VALUE_ROLES = [
    "data scientist", "applied scientist", "backend engineer",
    "software engineer", "data engineer"
]

NON_TECH_ROLES = [
    "hr manager", "marketing manager", "content writer", "graphic designer",
    "sales executive", "accountant", "civil engineer", "mechanical engineer",
    "business analyst", "project manager"
]

SENIORITY_TRAP_TITLES = [
    "principal", "staff", "architect", "head of", "director", "lead"
]

STRONG_RETRIEVAL_KEYWORDS = [
    "embeddings-based retrieval", "embedding based retrieval", "dense retrieval",
    "hybrid retrieval", "hybrid search", "semantic search", "vector search",
    "learning to rank", "ltr", "ranking system", "recommendation system",
    "recommender system", "recsys", "candidate matching", "job matching",
    "faiss", "pinecone", "milvus", "qdrant", "weaviate", "opensearch", "elasticsearch"
]

MEDIUM_RETRIEVAL_KEYWORDS = [
    "retrieval", "ranking", "recommendation", "personalization", "matching",
    "bm25", "ann index", "nearest neighbor", "vector database", "vector db",
    "embedding", "reranking", "re-ranking"
]

EVAL_KEYWORDS = [
    "ndcg", "mrr", "map", "precision@", "recall@", "offline evaluation",
    "ranking evaluation", "ab test", "a/b test", "online experiment",
    "click through", "click-through", "relevance"
]

PRODUCTION_KEYWORDS = [
    "production", "deployed", "shipped", "launched", "served", "real users",
    "latency", "scale", "million", "millions", "index refresh", "monitoring",
    "observability", "pipeline", "serving", "owned", "on-call"
]

LLM_KEYWORDS = [
    "rag", "llm", "llms", "fine-tuning", "finetuning", "lora", "qlora", "peft",
    "bge", "e5", "sentence-transformers", "transformer"
]

AI_SKILL_KEYWORDS = [
    "ai", "machine learning", "ml", "deep learning", "nlp", "llm", "rag",
    "computer vision", "image classification", "speech recognition", "tts",
    "fine-tuning", "transformer"
]

CV_SPEECH_ROBOTICS_KEYWORDS = [
    "computer vision", "image classification", "object detection",
    "speech recognition", "tts", "robotics"
]

# Company Lists
PRODUCT_COMPANIES = [
    "google", "meta", "facebook", "amazon", "microsoft", "netflix", "apple",
    "linkedin", "uber", "airbnb", "adobe", "salesforce", "atlassian", "flipkart",
    "razorpay", "paytm", "cred", "zomato", "swiggy", "meesho", "ola", "nykaa",
    "phonepe", "groww", "freshworks", "zoho", "inmobi", "makemytrip", "dream11",
    "myntra", "redbus"
]

CONSULTING_COMPANIES = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "mindtree", "ltimindtree", "hcl", "tech mahindra"
]

PRODUCT_INDUSTRIES = [
    "internet", "software", "saas", "e-commerce", "fintech", "marketplace",
    "consumer internet", "hr tech", "recruiting"
]

CONSULTING_INDUSTRIES = [
    "it services", "consulting", "professional services"
]

TIER1_LOCATION_TERMS = [
    "pune", "noida", "delhi", "ncr", "gurgaon", "gurugram", "hyderabad",
    "mumbai", "bangalore", "bengaluru"
]

# TRAP DICTIONARY - DO NOT TOUCH
# to catch false start dates or yoe in a company
COMPANY_FOUNDED_YEAR = {
    "openai": 2015,
    "anthropic": 2021,
    "perplexity": 2022,
    "mistral": 2023,
    "cohere": 2019,
    "hugging face": 2016,
    "pinecone": 2019,
    "weaviate": 2019,
    "qdrant": 2021,
    "langchain": 2022,
    "character.ai": 2021,
    "inflection ai": 2022,
}

# pipeline Params
PRUNING_TOP_K = 3000
FINAL_TOP_K = 100

TARGET_JD = (
    "Senior AI Engineer for production candidate-job matching. Strong evidence of "
    "embeddings-based retrieval, hybrid search, vector databases, ranking or "
    "recommendation systems, NDCG MRR MAP evaluation, A/B testing, Python, LLM "
    "reranking or fine-tuning, product shipping, and 5-9 years of hands-on applied "
    "ML engineering experience."
)
# just mashing all the keywords together for the semantic fallback function
FALLBACK_TERMS = (
    STRONG_RETRIEVAL_KEYWORDS + 
    MEDIUM_RETRIEVAL_KEYWORDS + 
    EVAL_KEYWORDS + 
    PRODUCTION_KEYWORDS + 
    LLM_KEYWORDS
)