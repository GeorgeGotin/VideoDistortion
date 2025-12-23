# VideoDistortions

Система генерации искажений с равнораспределенной силой  

## Описание задачи

Система реализует генератор искажений для хранимых видео с подбором параметров искажения под равномерное распределение итоговой метрики (пока что только PSNR). Реализованы:
- Сбор видео из открытых источников и из системы
- Прогон подготовленных искажений для генерации данных
- Хранение результатов прогонов
- Построение моделей, предсказывающих результаты искажения для конкретного видео
- Подбор оптимальных генетическим алгоритмом
- Логирование всех этапов
- Использование объединённого API

## Структура проекта

Система состоит из 5 независимых микросервисов:

1. **Collector** (порт 5001) - сбор оригинальных видео, построение искаженных, подсчёт метрик качества, логирование
2. **Storage** (порт 5002) - хранилище всех данных и известных батчей (SQLite)
3. **ML Service** (порт 5003) - подготовка новых параметров искажений, обучение, тестирование и инференс моделей
4. **Web Master** (порт 5004) - API Gateway, единая точка входа
5. **Visualization** (порт 5005) - интерфейс для управления системой

### 1. Collector
Осуществляет подкачку видео из внешних источников по URL-адресу, либо копирование из локальной системы. На загруженных видео возможны прогоны различных искажений с заданными параметрами искажений и автоматическим подсчётом метрики (PSNR) на них.

### 2. Storage
Используя SQLite3 хранит информацию о хранимых видео и результатов прогонов фильтров на них. Может как выдавать полный батч по паре видео-фильтр, так и производить дополнение по конкретным наборам параметров, с обращением к Collector.

### 3. ML Service
Реализует создание, обучение, хранение, тестирование и применение ML моделей. В качестве целевого аргумента используется метрика (PSNR). Основная идея использования -- более легковесные прогоны с перебором параметров.

Также есть модуль подготовки батча с приближением конкретной оценки метрики, для чего используется генетический алгоритм NSGA-II.

### 4. Web Master
Осуществляет проксирование запросов к первым 3 сервисам и используется в основном модулем Visualization

### 5. Vizualization
UGI для работы с системой. 

## Быстрый старт

### 1.
```bash
docker --version
docker-compose --version
```

### 2.
```bash
cd VideoDistortion

docker-compose up --build
```

или в фоновом режиме:
```bash
docker-compose up -d --build
```

### 3.

Проверьте через API:
```bash
curl http://localhost:5004/health
```

### 4.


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

### 5. Остановка

```bash
docker-compose down
```

Для полной очистки:
```bash
docker-compose down -v
```

### Проблемы?

Проверьте логи:
```bash
docker-compose logs
docker-compose logs collector
docker-compose logs ml_service
```
