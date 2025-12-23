FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY local_config.json .
COPY app.py .
COPY templates/ templates/
COPY static/ static/

CMD ["python", "app.py"]

