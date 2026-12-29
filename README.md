# PredictorWin Python Engine (FastAPI)

Serveur optionnel d'analyse statistique, de backtest hors échantillon (Brier, log-loss, calibration), d'audit d'uniformité (KS + χ²) et de vérification cryptographique (`provably fair`).

## Lancement local

```bash
cd python-engine
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Variables d'environnement

- `PYTHON_ENGINE_TOKEN` (optionnel) : jeton Bearer exigé sur `/api/v1/*`.
- Côté application TanStack Start (`.env` serveur) :
  - `PYTHON_ENGINE_URL=http://127.0.0.1:8000`
  - `PYTHON_ENGINE_TOKEN=<même jeton>`

## Endpoints

- `GET /health`
- `POST /api/v1/analyze/crash`
- `POST /api/v1/analyze/mines` (probabilité exacte, aucune prédiction de case)
- `POST /api/v1/verify/round`

## Déploiement gratuit possible

Compatible avec tout hébergeur Python gratuit (ex. Render free web service, Railway trial, Fly.io). Commande de démarrage : `uvicorn app:app --host 0.0.0.0 --port $PORT`.
