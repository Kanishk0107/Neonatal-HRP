"""Minimal inference API. No PHI is accepted, stored, or logged."""
import os, time
from collections import defaultdict
from typing import Literal
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Neonatal Risk Lab API", version="0.1.0")
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET","POST"], allow_headers=["*"])
hits = defaultdict(list)

class Profile(BaseModel):
    gestational_age_weeks: float = Field(ge=20, le=45)
    birth_weight_g: float = Field(ge=200, le=7000)
    apgar_5min: int = Field(ge=0, le=10)
    maternal_hypertension: Literal[0, 1] = 0

@app.middleware("http")
async def rate_limit(request: Request, call_next):
    key = request.client.host if request.client else "unknown"; now = time.time(); hits[key] = [t for t in hits[key] if t > now-60]
    if len(hits[key]) >= 60: raise HTTPException(429, "Rate limit exceeded")
    hits[key].append(now); return await call_next(request)

@app.get("/health")
def health(): return {"status":"ok", "model_status":"demo_only", "clinical_validation":False}

@app.post("/v1/predict")
def predict(profile: Profile):
    p = profile.model_dump(); score = .48-(p["gestational_age_weeks"]-32)*.025-(p["birth_weight_g"]-1650)*.00004-(p["apgar_5min"]-7)*.025+p["maternal_hypertension"]*.08
    score = round(min(.95, max(.04, score)), 4)
    return {"score":score,"label":"research_signal","model":"demo-deterministic-v0","explanation_status":"not_available","disclaimer":"Synthetic demonstration only; not a clinical prediction or recommendation."}
