Сервис описывает фотографии с помощью SmolVLM-256M-Instruct.

Из корня клонированного репозитория перейти в `starter/`, скачать веса с
проверкой SHA-256 и запустить 9 тестов готовой части:

```bash
cd homework/02-model-service/starter
bash run_tools.sh python download_model.py
bash run_tools.sh pytest -q tests/test_given.py
```

## Тестирование

Дополнительные тесты находятся в `tests/test_caption_input.py`:\
`test_png_at_pixel_limit_is_accepted`: на вход PNG 1024×1024, ровно 1 048 576 пикселей, проверяется ошибочное отклонение допустимой границы, например при замене `>` на `>=` в проверке числа пикселей\
`test_valid_gif_is_rejected`: на вход GIF 16×16, проверяется отклонение неподдерживаемого формата изображения

Команды тестирования (из `starter/`):

```bash
bash run_tools.sh python -m grpc_tools.protoc -Iproto \
  --python_out=. --grpc_python_out=. proto/predict.proto
bash run_tools.sh pytest -q
```

![alt text](images/image.png)

## Сборка и запуск сервисов

```bash
docker build -t hw2:model .
docker volume create hw2-logs
```

Сеть `hw2-network` создаётся скриптом `run_tools.sh` на этапе подготовки.
Запустить оба сервиса из одного образа:

```bash
docker run -d --name hw2-http --network hw2-network \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/../assets,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http

docker run -d --name hw2-grpc --network hw2-network \
  -p 127.0.0.1:50051:50051 \
  --mount "type=bind,source=$PWD/../assets,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model grpc
```

![alt text](images/image-1.png)

Дождаться готовности сервисов: `curl` повторяет подключение во время загрузки
HTTP-сервиса, а проверка gRPC ожидает доступности канала.
`docker logs` выводит журнал, в котором должна появиться строка `gRPC ready`:

```bash
curl --fail --retry 60 --retry-delay 2 --retry-connrefused \
  --retry-max-time 180 http://127.0.0.1:8000/health
docker exec hw2-grpc python -c \
  'import grpc; channel = grpc.insecure_channel("127.0.0.1:50051"); grpc.channel_ready_future(channel).result(timeout=180); channel.close()'
docker logs hw2-grpc
```

![alt text](images/image-2.png)

## Проверки результата и хранения данных

### Совпадение Python, HTTP и gRPC

```bash
bash run_tools.sh python check.py \
  --http http://hw2-http:8000 --grpc hw2-grpc:50051 \
  --report state/responses.json
```

![alt text](images/image-3.png)

### Запрет записи в каталог модели

```bash
docker exec hw2-http python -c \
  'from pathlib import Path; Path("/models/write-probe").write_text("x")'
```

![alt text](images/image-4.png)

### Общий журнал и сохранность после замены контейнеров

Показать ответы клиента, сохранить ID первого gRPC-запроса в переменную
`grpc_request_id` и найти его в журнале из HTTP-контейнера. Наличие записи
с `"protocol": "grpc"` подтверждает, что журнал общий:

```bash
cat state/responses.json
grpc_request_id=$(bash run_tools.sh python -c \
  'import json; from pathlib import Path; print(next(item["request_id"] for item in json.loads(Path("state/responses.json").read_text()) if item["protocol"] == "grpc"))')
docker exec hw2-http cat /logs/requests.jsonl | grep -F -- "$grpc_request_id"
```

Удалить оба контейнера и запустить новый HTTP-контейнер с тем же томом
`hw2-logs`. После его готовности найти запись с прежним ID — она должна
сохраниться после замены контейнеров:

```bash
docker rm -f hw2-http hw2-grpc

docker run -d --name hw2-http --network hw2-network \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/../assets,target=/models,readonly" \
  --mount type=volume,source=hw2-logs,target=/logs \
  hw2:model http

curl --fail --retry 60 --retry-delay 2 --retry-connrefused \
  --retry-max-time 180 http://127.0.0.1:8000/health
docker exec hw2-http cat /logs/requests.jsonl | grep -F -- "$grpc_request_id"
```

Удалить проверочный контейнер, чтобы освободить имя:

```bash
docker rm -f hw2-http
```

### Запуск без весов

```bash
hw2_empty_dir=$(mktemp -d)
docker run --rm \
  --mount "type=bind,source=$hw2_empty_dir,target=/models,readonly" \
  hw2:model http
```

![alt text](images/image-5.png)

Удалить пустой временный каталог, созданный для проверки запуска без весов:

```bash
rmdir "$hw2_empty_dir"
```
