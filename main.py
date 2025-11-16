!pip install lightgbm sentence-transformers scikit-learn pandas numpy joblib

import argparse, os, json, warnings
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import ndcg_score
import joblib

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except Exception:
    SBERT_AVAILABLE = False

try:
    from lightgbm import LGBMRanker
    LGB_AVAILABLE = True
except Exception:
    LGB_AVAILABLE = False

warnings.filterwarnings("ignore")

@dataclass
class Config:
    tfidf_max_features: int = 20000
    tfidf_ngram: tuple = (1,2)
    sbert_model_name: str = "all-MiniLM-L6-v2"
    random_state: int = 42
    n_splits: int = 3
    lgb_learning_rate: float = 0.1
    lgb_n_estimators: int = 300
    lgb_num_leaves: int = 31

def synthesize_placement_dataset(n_jobs=50, n_students=200, rng_seed=42):
    rng = np.random.RandomState(rng_seed)
    skills_pool = ["python","tensorflow","pytorch","nlp","cv","sql","aws","docker","react","node","c++","java"]
    roles = ["ml engineer", "data scientist", "backend engineer", "frontend engineer", "data analyst"]
    students = []
    for s in range(n_students):
        sk = rng.choice(skills_pool, size=rng.randint(2,6), replace=False).tolist()
        txt = f"student_{s} " + " ".join(sk) + f" projects {rng.choice(['nlp','vision','systems'])}"
        students.append({
            "student_id": f"S{s:04d}",
            "resume_text": txt,
            "student_experience_years": float(rng.randint(0,6)),
            "student_degree": rng.choice(["BTech","MTech","PhD"]),
            "student_cgpa": round(5.0 + rng.rand()*5.0,2),
            "skills_student": ",".join(sk)
        })
    jobs = []
    rows = []
    for j in range(n_jobs):
        role = rng.choice(roles)
        req_sk = rng.choice(skills_pool, size=rng.randint(2,5), replace=False).tolist()
        job_text = f"{role} " + " ".join(req_sk) + " responsibilities include teamwork communication"
        jobs.append({
            "job_id": f"J{j:03d}",
            "job_title": role,
            "job_text": job_text,
            "required_experience_years": float(rng.randint(0,5)),
            "required_degree":"BTech",
            "required_min_cgpa":6.0,
            "skills_job":",".join(req_sk)
        })
        candidates = rng.choice(students, size=min(len(students), rng.randint(40,80)), replace=False)
        for c in candidates:
            sset = set(c["skills_student"].split(","))
            jset = set(req_sk)
            inter = len(sset & jset)
            label = int(inter >= 3) + int((c["student_experience_years"] >= 2))
            rows.append({
                "job_id": jobs[-1]["job_id"],
                "student_id": c["student_id"],
                "job_text": jobs[-1]["job_text"],
                "resume_text": c["resume_text"],
                "label": label,
                "student_experience_years": c["student_experience_years"],
                "required_experience_years": jobs[-1]["required_experience_years"],
                "student_cgpa": c["student_cgpa"],
                "required_min_cgpa": jobs[-1]["required_min_cgpa"],
                "skills_job": jobs[-1]["skills_job"],
                "skills_student": c["skills_student"],
            })
    return pd.DataFrame(rows)

class FeatureBuilder:
    def __init__(self, cfg: Config, use_sbert=True):
        self.cfg = cfg
        self.tfidf = TfidfVectorizer(max_features=cfg.tfidf_max_features, ngram_range=cfg.tfidf_ngram, min_df=1)
        self.use_sbert = use_sbert and SBERT_AVAILABLE
        self.sbert = SentenceTransformer(cfg.sbert_model_name) if self.use_sbert else None

    def fit_transform(self, df: pd.DataFrame):
        self.tfidf.fit(df["job_text"].tolist() + df["resume_text"].tolist())
        tf_job = self.tfidf.transform(df["job_text"])
        tf_resume = self.tfidf.transform(df["resume_text"])
        cos = np.array((tf_job.multiply(tf_resume)).sum(axis=1)).ravel()[:, None]
        def skill_feats(job, res):
            jset = set(job.lower().replace(",", " ").split())
            rset = set(res.lower().replace(",", " ").split())
            inter = len(jset & rset)
            union = max(1, len(jset | rset))
            return [inter, inter/union]
        inters, jaccs = zip(*[skill_feats(j,r) for j,r in zip(df["skills_job"], df["skills_student"])])
        inters, jaccs = np.array(inters)[:,None], np.array(jaccs)[:,None]
        exp_diff = (df["student_experience_years"] - df["required_experience_years"]).values[:,None]
        cgpa_diff = (df["student_cgpa"] - df["required_min_cgpa"]).values[:,None]
        if self.use_sbert:
            job_emb = self.sbert.encode(df["job_text"].tolist(), show_progress_bar=False)
            res_emb = self.sbert.encode(df["resume_text"].tolist(), show_progress_bar=False)
            norm_j = job_emb / (np.linalg.norm(job_emb, axis=1, keepdims=True) + 1e-9)
            norm_r = res_emb / (np.linalg.norm(res_emb, axis=1, keepdims=True) + 1e-9)
            sbert_cos = np.sum(norm_j * norm_r, axis=1)[:,None]
        else:
            sbert_cos = np.zeros((len(df),1))
        X = np.hstack([cos, sbert_cos, inters, jaccs, exp_diff, cgpa_diff])
        names = ["tfidf_cos","sbert_cos","skill_inter","skill_jaccard","exp_diff","cgpa_diff"]
        return X, names

    def transform(self, df: pd.DataFrame):
        tf_job = self.tfidf.transform(df["job_text"])
        tf_resume = self.tfidf.transform(df["resume_text"])
        cos = np.array((tf_job.multiply(tf_resume)).sum(axis=1)).ravel()[:, None]
        def skill_feats(job, res):
            jset = set(job.lower().replace(",", " ").split())
            rset = set(res.lower().replace(",", " ").split())
            inter = len(jset & rset)
            union = max(1, len(jset | rset))
            return [inter, inter/union]
        inters, jaccs = zip(*[skill_feats(j,r) for j,r in zip(df["skills_job"], df["skills_student"])])
        inters, jaccs = np.array(inters)[:,None], np.array(jaccs)[:,None]
        exp_diff = (df["student_experience_years"] - df["required_experience_years"]).values[:,None]
        cgpa_diff = (df["student_cgpa"] - df["required_min_cgpa"]).values[:,None]
        if self.use_sbert:
            job_emb = self.sbert.encode(df["job_text"].tolist(), show_progress_bar=False)
            res_emb = self.sbert.encode(df["resume_text"].tolist(), show_progress_bar=False)
            norm_j = job_emb / (np.linalg.norm(job_emb, axis=1, keepdims=True) + 1e-9)
            norm_r = res_emb / (np.linalg.norm(res_emb, axis=1, keepdims=True) + 1e-9)
            sbert_cos = np.sum(norm_j * norm_r, axis=1)[:,None]
        else:
            sbert_cos = np.zeros((len(df),1))
        X = np.hstack([cos, sbert_cos, inters, jaccs, exp_diff, cgpa_diff])
        return X

def train_ltr(df, cfg, model_dir="./model"):
    os.makedirs(model_dir, exist_ok=True)
    fb = FeatureBuilder(cfg, use_sbert=True)
    X, names = fb.fit_transform(df)
    y = df["label"].astype(float).values
    groups = df["job_id"].astype(str).values
    gkf = GroupKFold(n_splits=min(cfg.n_splits, len(np.unique(groups))))
    ndcgs = []
    for train_idx, val_idx in gkf.split(X, y, groups):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        def group_counts(idx):
            g = df.iloc[idx]["job_id"].values
            uniq, cts = np.unique(g, return_counts=True)
            return cts.tolist()
        g_tr, g_va = group_counts(train_idx), group_counts(val_idx)
        model = LGBMRanker(objective="lambdarank", learning_rate=cfg.lgb_learning_rate,
                           n_estimators=cfg.lgb_n_estimators, num_leaves=cfg.lgb_num_leaves,
                           random_state=cfg.random_state)
        model.fit(X_tr, y_tr, group=g_tr)
        preds = model.predict(X_va)
        val_df = df.iloc[val_idx].copy()
        val_df["pred"] = preds
        ndcg_vals = []
        for jid, grp in val_df.groupby("job_id"):
            ndcg_vals.append(ndcg_score([grp["label"].values], [grp["pred"].values], k=10))
        ndcgs.append(np.mean(ndcg_vals))
    print(f"Average CV NDCG@10: {np.mean(ndcgs):.4f}")
    joblib.dump({"feature_builder": fb, "model": model}, os.path.join(model_dir, "placement_ltr.joblib"))
    print("✅ Model saved at:", os.path.join(model_dir, "placement_ltr.joblib"))

def rank_students_for_job(model_path, job, students_df, topk=5):
    bundle = joblib.load(model_path)
    fb = bundle["feature_builder"]
    model = bundle["model"]
    df = pd.DataFrame([{
        "job_id": job["job_id"],
        "job_text": job["job_text"],
        "resume_text": s["resume_text"],
        "student_experience_years": s["student_experience_years"],
        "required_experience_years": job["required_experience_years"],
        "student_cgpa": s["student_cgpa"],
        "required_min_cgpa": job["required_min_cgpa"],
        "skills_job": job["skills_job"],
        "skills_student": s["skills_student"],
        "student_id": s["student_id"]
    } for _, s in students_df.iterrows()])
    X = fb.transform(df)
    df["score"] = model.predict(X)
    ranked = df.sort_values("score", ascending=False).head(topk)
    return ranked[["student_id","score","resume_text","skills_student"]]

print("🎓 Synthesizing training data...")
df = synthesize_placement_dataset()
train_ltr(df, Config(), "./model")

import json
job = {
    "job_id": "J001",
    "job_title": "Data Scientist",
    "job_text": "Looking for data scientist skilled in python, tensorflow, and SQL",
    "required_experience_years": 1,
    "required_degree": "BTech",
    "required_min_cgpa": 7.0,
    "skills_job": "python,tensorflow,sql"
}
students = pd.DataFrame([
    {"student_id":"S001", "resume_text":"Experienced in python and SQL", "student_experience_years":2, "student_degree":"BTech", "student_cgpa":8.0, "skills_student":"python,sql"},
    {"student_id":"S002", "resume_text":"Expert in Java and React", "student_experience_years":1, "student_degree":"BTech", "student_cgpa":7.5, "skills_student":"java,react"},
    {"student_id":"S003", "resume_text":"Good with tensorflow and machine learning", "student_experience_years":3, "student_degree":"MTech", "student_cgpa":8.5, "skills_student":"tensorflow,ml"}
])

print("\n📊 Ranking Students for Job...\n")
ranked = rank_students_for_job("./model/placement_ltr.joblib", job, students, topk=3)
print(ranked)
