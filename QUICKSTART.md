# Быстрый старт

## 1.
```bash
docker --version
docker-compose --version
```

## 2.
```bash
cd VideoDistortion

docker-compose up --build
```

или в фоновом режиме:
```bash
docker-compose up -d --build
```

## 3.

Проверьте через API:
```bash
curl http://localhost:5004/health
```

## 4.

### Через API

**Сбор данных:**
```bash
curl -X POST http://localhost:5004/collector/load \
  -H "Content-Type: application/json" \
  -d '{"video_url": "https://media.xiph.org/video/derf/y4m/aspen_1080p.y4m"}'
```
```bash
curl -X POST http://localhost:5004/storage/get_batch \
  -H "Content-Type: application/json" \
  -d '{"video_name": "aspen_1080p.y4m", 
      "filter_name" : "jpeg_compression", 
      "params" : [
          {"quality":10},
          {"quality":20},
          {"quality":40},
          {"quality":60},
          {"quality":80}
                ]}'
```

**Подготовка первого батча:**
```bash
curl -X POST http://localhost:5004/ml/prepare \
  -H "Content-Type: application/json" \
  -d '{
    "video_name": "aspen_1080p.y4m",
    "filter_name" : "jpeg_compression",
    "target": 10,
    "generation_size": 5
  }' \
  -o aspen_1080p_jpeg_compression_first_batch.json
```

**Обучение модели:**
```bash
curl -X POST http://localhost:5004/ml/train \
  -H "Content-Type: application/json" \
  -d '{
    "video_name": "aspen_1080p.y4m",
    "filter_name" : "jpeg_compression"
  }'
```

**Предсказание:**
```bash
curl -X POST http://localhost:5004/ml/test/model_jpeg_compression_aspen_1080p \
  -H "Content-Type: application/json" \
  -d '{
    "data" : "aspen_1080p_jpeg_compression_first_batch.json"
  }'
```

## 5. Остановка

```bash
docker-compose down
```

Для полной очистки:
```bash
docker-compose down -v
```

## Проблемы?

Проверьте логи:
```bash
docker-compose logs
docker-compose logs collector
docker-compose logs ml_service
```

