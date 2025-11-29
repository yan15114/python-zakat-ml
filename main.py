from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# CORS supaya Laravel bisa panggil (jika beda port)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # development only, production: spesifik domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load('model.pkl')

class MustahikIn(BaseModel):
    pendapatan: float
    tanggungan: int
    rumah: int
    pekerjaan: int

@app.post("/predict")
def predict(data: MustahikIn):
    X = np.array([[data.pendapatan, data.tanggungan, data.rumah, data.pekerjaan]])
    prob = model.predict_proba(X)[0]  # [prob_class0, prob_class1]
    pred = int(model.predict(X)[0])
    # map class to label
    label = "mustahik" if pred==1 else "bukan_mustahik"
    confidence = float(prob[1])  # prob of class 1
    # simple explain: feature importances
    try:
        fi = model.feature_importances_.tolist()
    except:
        fi = []
    return {
        "label": label,
        "pred": pred,
        "confidence": confidence,
        "feature_importances": {
            "pendapatan": fi[0] if fi else None,
            "tanggungan": fi[1] if fi else None,
            "rumah": fi[2] if fi else None,
            "pekerjaan": fi[3] if fi else None
        },
        "raw_proba": {"class_0": float(prob[0]), "class_1": float(prob[1])}
    }
