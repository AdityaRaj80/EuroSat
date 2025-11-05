
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uvicorn
import io, json
from PIL import Image
import torch
import torchvision.transforms as T

# --- load deploy config & TorchScript ---
CFG_PATH = "deploy_config.json"
TS_PATH  = "model_torchscript.pt"

with open(CFG_PATH, "r") as f:
    CFG = json.load(f)

CLASSES = CFG["classes"]
IMG_SIZE = CFG.get("img_size", 64)
MEAN = CFG.get("normalize_mean", [0.485, 0.456, 0.406])
STD  = CFG.get("normalize_std",  [0.229, 0.224, 0.225])

device = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.jit.load(TS_PATH, map_location=device).eval()

transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

app = FastAPI(title="EuroSAT Land-Use Classifier",
              description="Predict Agriculture | Urban | Water | Barren from RGB satellite tiles.",
              version="1.0")

@app.get("/")
def root():
    return {"ok": True, "message": "Use POST /predict with an RGB image."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0].tolist()
            idx = int(logits.argmax(1).item())
        return JSONResponse({
            "prediction": CLASSES[idx],
            "probs": {CLASSES[i]: float(p) for i, p in enumerate(probs)}
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
