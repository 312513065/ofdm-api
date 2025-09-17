FROM python:3.10-slim

# 設定工作目錄
WORKDIR /app

# 安裝套件
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 複製整個專案 (包含模型檔)
COPY predict_api.py .
COPY model.py .
COPY trained_model_cnn.pt .
COPY trained_model_lstm.pt .
COPY trained_model_transformer.pt .

# 啟動 FastAPI 服務
CMD ["uvicorn", "predict_api:app", "--host", "0.0.0.0", "--port", "8000"]