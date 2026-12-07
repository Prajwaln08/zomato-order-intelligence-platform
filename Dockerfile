FROM python:3.12-slim

WORKDIR /app

# Dependencies first, so this layer is cached until requirements.txt changes; torch comes from the CPU-only index.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Code, models, prompts and the data files the service reads at start-up.
COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
