FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple \
      "torch==2.15.0+cpu" && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "run_experiment.py", "--output", "outputs"]
