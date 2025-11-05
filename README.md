# Land-Use Suitability Classification (EuroSAT RGB)

**Goal:** Classify Sentinel-2 satellite tiles into **Agriculture | Urban | Water | Barren** using ResNet50 transfer learning.
**Best Test Accuracy:** ~98 %

---

## 📁 Repo Structure
- `app.py` — FastAPI app exposing `/predict`
- `model_torchscript.pt` — TorchScript model
- `deploy_config.json` — class list + preprocessing details
- `requirements.txt`, `Dockerfile` — deployment files
- `README_DAY1.txt`, `README_DAY2.txt` — training and explainability notes

---

## 🧠 Run locally
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8080
# Then POST /predict with an RGB image
```

## 🐳 Docker
```bash
docker build -t eurosat-app .
docker run -p 8080:8080 eurosat-app
```

## 🧪 Example curl
```bash
curl -X POST http://localhost:8080/predict \
  -F "file=@example.jpg"
```

---

## ✈️ Airbus Relevance
- Mirrors Airbus Defence & Space tasks: land-type classification for planning, defence and sustainability.
- Easily extendable to multi-band analysis (EuroSAT-AllBands) or solar-potential estimation.
