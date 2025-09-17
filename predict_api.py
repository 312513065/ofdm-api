from fastapi import FastAPI, Body           # ← 加入 Body
from typing import List
import torch
from model import OFDMNet_CNN, OFDMNet_LSTM, OFDMNet_Transformer

app = FastAPI()

device = torch.device("cpu")
models = {
    "cnn": OFDMNet_CNN().to(device),
    "lstm": OFDMNet_LSTM().to(device),
    "transformer": OFDMNet_Transformer().to(device)
}

for name, m in models.items():
    ckpt = f"trained_model_{name}.pt"
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()

@app.post("/predict")
def predict(
    model_name: str = "transformer",                     # 仍然從 query 參數讀取
    input_data: List[float] = Body(..., embed=True)      # ✅ 指定從 JSON body 讀
):
    if model_name not in models:
        return {"error": f"Model {model_name} not found"}

    arr = torch.tensor(input_data, dtype=torch.float32)
    if arr.numel() != 64 * 5:
        return {"error": f"Input length {arr.numel()} is not 320 (must be 64*5)"}

    x = arr.view(1, 64, 5)

    with torch.no_grad():
        y = models[model_name](x).tolist()
    return {"model": model_name, "prediction": y}