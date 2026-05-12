import math

# ─────────────────────────────────────────
# SKILL_ALIASES (Exact as provided)
# ─────────────────────────────────────────
SKILL_ALIASES = {
    # Languages
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    # ML / Data
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    # Web — Frontend
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    # Web — Backend
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",
    # Databases
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    # DevOps / Cloud
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",
    # Mobile
    "android": "android",
    "firebase": "firebase",
    # CS Fundamentals
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}

# ─────────────────────────────────────────
# RESUME DATASET
# ─────────────────────────────────────────
RESUMES = [
    ("01", "Arjun Sharma",    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"),
    ("02", "Priya Nair",      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("03", "Rahul Gupta",     "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("04", "Sneha Patel",     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("05", "Vikram Singh",    "C++, Algoritms, Data Structure, competitive programming, python"),
    ("06", "Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("07", "Karan Mehta",     "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("08", "Deepika Rao",     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("09", "Aditya Kumar",    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("10", "Meera Iyer",      "python, R, statistics, ML, regression, clustering, Power-BI"),
]

# ─────────────────────────────────────────
# JOB DESCRIPTIONS
# ─────────────────────────────────────────
JDS = [
    ("JD-1", "Kakao (ML Engineer)",
     "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
     "NLP, BERT, Feature Engineering, Statistics"),
    ("JD-2", "Naver (Backend Engineer)",
     "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
     "REST API, CI/CD, Redis"),
    ("JD-3", "Line (Frontend Engineer)",
     "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
     "Node.js, GraphQL, Redux, Jest, AWS"),
]

# ─────────────────────────────────────────
# STEP 1 & 2: NORMALIZE + DEDUPLICATE
# ─────────────────────────────────────────
def normalize(raw_string):
    """
    1. Lowercase
    2. Try multi-word alias matches on each comma-token first
    3. Fall back to single-token alias lookup
    4. Discard unknowns
    5. Deduplicate while preserving order
    """
    # Sort alias keys longest-first so multi-word phrases match before substrings
    sorted_keys = sorted(SKILL_ALIASES.keys(), key=lambda k: len(k), reverse=True)

    raw_tokens = [t.strip().lower() for t in raw_string.split(",")]
    canonical = []

    for token in raw_tokens:
        matched = False
        # Try every alias key (longest first) to see if it appears in this token
        for key in sorted_keys:
            if key in token:
                canonical.append(SKILL_ALIASES[key])
                matched = True
                break
        # If nothing matched, token is discarded (as per rules)

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for skill in canonical:
        if skill not in seen:
            seen.add(skill)
            deduped.append(skill)

    return deduped


# ─────────────────────────────────────────
# STEP 3: BUILD VOCABULARY
# ─────────────────────────────────────────
def build_vocabulary(all_normalized):
    vocab_set = set()
    for skills in all_normalized:
        vocab_set.update(skills)
    return sorted(vocab_set)


# ─────────────────────────────────────────
# STEP 4: COMPUTE TF-IDF
# ─────────────────────────────────────────
def compute_df(all_normalized, vocab):
    df = {skill: 0 for skill in vocab}
    for skills in all_normalized:
        skill_set = set(skills)
        for skill in vocab:
            if skill in skill_set:
                df[skill] += 1
    return df


def compute_tfidf_vector(normalized_skills, vocab, df):
    N_resumes = 10
    n_skills = len(normalized_skills)  # unique skills in this resume
    skill_set = set(normalized_skills)

    vector = []
    for skill in vocab:
        if skill in skill_set:
            tf = 1.0 / n_skills
            idf = math.log(N_resumes / df[skill])
            vector.append(tf * idf)
        else:
            vector.append(0.0)
    return vector


# ─────────────────────────────────────────
# STEP 5: BUILD JD BINARY VECTORS
# ─────────────────────────────────────────
def build_jd_vector(required_raw, preferred_raw, vocab):
    combined_raw = required_raw + ", " + preferred_raw
    jd_skills = set(normalize(combined_raw))
    return [1 if skill in jd_skills else 0 for skill in vocab]


# ─────────────────────────────────────────
# STEP 6: COSINE SIMILARITY
# ─────────────────────────────────────────
def dot_product(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(sum(x * x for x in a))

def cosine_similarity(a, b):
    n_a = norm(a)
    n_b = norm(b)
    if n_a == 0 or n_b == 0:
        return 0.0
    return dot_product(a, b) / (n_a * n_b)


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    # --- Normalize all resumes ---
    all_normalized = []
    print("=" * 60)
    print("STAGE 1-2: NORMALIZED & DEDUPLICATED SKILLS")
    print("=" * 60)
    for rid, name, raw in RESUMES:
        norm_skills = normalize(raw)
        all_normalized.append(norm_skills)
        print(f"{rid} {name}: {norm_skills}")

    # --- Build vocabulary ---
    vocab = build_vocabulary(all_normalized)
    print(f"\nSTAGE 3: VOCABULARY ({len(vocab)} skills)")
    print(vocab)

    # --- Compute df ---
    df = compute_df(all_normalized, vocab)

    # --- Compute TF-IDF vectors ---
    print("\nSTAGE 4: TF-IDF VECTORS (non-zero entries)")
    tfidf_vectors = []
    for i, (rid, name, _) in enumerate(RESUMES):
        vec = compute_tfidf_vector(all_normalized[i], vocab, df)
        tfidf_vectors.append(vec)
        nonzero = {vocab[j]: round(vec[j], 6) for j in range(len(vocab)) if vec[j] > 0}
        print(f"  {name}: {nonzero}")

    # --- Build JD vectors ---
    print("\nSTAGE 5: JD BINARY VECTORS")
    jd_vectors = []
    for jd_id, jd_label, req, pref in JDS:
        jvec = build_jd_vector(req, pref, vocab)
        jd_vectors.append(jvec)
        jd_skills = {vocab[j] for j in range(len(vocab)) if jvec[j] == 1}
        print(f"  {jd_id} {jd_label}: {sorted(jd_skills)}")

    # --- Cosine similarity & ranking ---
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    for jd_idx, (jd_id, jd_label, _, _) in enumerate(JDS):
        scores = []
        for r_idx, (_, name, _) in enumerate(RESUMES):
            sim = cosine_similarity(tfidf_vectors[r_idx], jd_vectors[jd_idx])
            scores.append((name, sim))

        # Sort: descending score, then alphabetical name for ties
        scores.sort(key=lambda x: (-x[1], x[0]))
        top3 = scores[:3]

        print(f"\n{jd_id} — {jd_label}")
        result = ", ".join(f"{name}({score:.2f})" for name, score in top3)
        print(result)

        # Detailed scores for verification
        print("  [All scores]")
        for name, score in scores:
            print(f"    {name}: {score:.6f}")


if __name__ == "__main__":
    main()