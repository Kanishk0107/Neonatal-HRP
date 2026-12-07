# Neonatal Health Risk Prediction (research scaffold)

An auditable, research-oriented starter project for neonatal health risk prediction. It is intentionally not a medical device and must not be used for diagnosis, triage, or treatment.

## Scope and scientific guardrails

- No real patient records are bundled or logged.
- The included demo data generator is synthetic and is never described as clinical evidence.
- Training and evaluation code uses a fitted preprocessing pipeline, patient/group-aware splitting when an identifier exists, and an explicit leakage audit.
- Results are for method development only. Before any scientific claim, replace the demo source with an approved, documented dataset and obtain ethics/data-use approval.

## Repository layout

- `app/` — Next.js dashboard with interactive risk profile, model caveats, and charts.
- `api/` — FastAPI inference service with validation, rate limiting, and safe response language.
- `ml/` — reproducible ingestion, preprocessing, baseline/comparative models, metrics, and SHAP-compatible explanations.
- `notebooks/neonatal_risk_baseline.ipynb` — Colab-ready notebook that runs the same pipeline.
- `docs/DATA_PROTOCOL.md` — evidence-based dataset sourcing and governance protocol.
- `.github/workflows/ci.yml` — frontend and Python quality checks.

## Quick start

```bash
npm install
npm run dev
```

The UI runs at `http://localhost:3000`. The API is independently deployable:

```bash
cd api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

For a real dataset, follow `docs/DATA_PROTOCOL.md`, place an approved CSV at `data/approved/neonatal.csv` (ignored by git), then run `python ml/train.py --input data/approved/neonatal.csv --output artifacts/model.joblib` in an environment with Python/scikit-learn installed. Never commit restricted data or model artifacts derived from it.

## Deployment

The frontend is Vercel-ready (`vercel.json` and `NEXT_PUBLIC_API_URL`). Deploy `api/` to a Python ASGI host such as Render, Railway, Fly.io, or Cloud Run, configure CORS to the Vercel origin, then set `NEXT_PUBLIC_API_URL` in Vercel. A frontend-only demo mode remains available when no API URL is configured.

