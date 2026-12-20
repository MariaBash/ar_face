# Emotion AR — распознавание эмоций по лицу в реальном времени

Python + OpenCV + PyTorch + MediaPipe. Всё работает локально, без облака.

## Установка
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Данные
Скачай FER2013 (Kaggle, версия с картинками) / RAF-DB / AffectNet и разложи по папкам:
```
data/train/<emotion>/*.jpg
data/test/<emotion>/*.jpg
```
Названия папок = классы (angry, disgust, fear, happy, neutral, sad, surprise).
Порядок классов сохраняется в чекпоинт автоматически.

## Обучение
```bash
python train.py --data data --epochs 40
```
Результат: `weights/emotion_net.pt`. На GPU ~несколько минут, на CPU — дольше, но для 48×48 терпимо.

## Запуск
```bash
python app.py                   # камера
python app.py --source 1        # другая камера
python app.py --source clip.mp4 # видео
```
Клавиши: `q` выход, `m` зеркало, `b` полоски вероятностей, `k` ключевые точки.

## Почему быстро
- MediaPipe BlazeFace (short-range) — детекция за ~2–5 мс на CPU
- Лёгкая CNN (~1.2M параметров), вход 48×48 grayscale, все лица — одним батчем
- Захват кадров в отдельном потоке (нет накопления буфера камеры)
- EMA-сглаживание вместо тяжёлой временной модели
