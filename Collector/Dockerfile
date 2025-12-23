FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY local_config.json .
COPY app.py .
COPY runner.py .
COPY tools_io.py .


RUN mkdir -p /app/dataset /app/logs

CMD ["python", "app.py"]

