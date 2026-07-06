# Meme ML Monkeys

Небольшое приложение на Python, которое распознаёт жесты рук и выражение лица через веб-камеру и переключает мемы с обезьянками в реальном времени.

Для распознавания используются OpenCV и MediaPipe. Модели и изображения уже находятся в папке `Data`.

## Возможности

- распознавание до двух рук;
- анализ мимики лица;
- четыре состояния: love, scared, idea и sneaky;
- автоматический и ручной режимы;
- выбор камеры и backend захвата видео.

## Установка

Требуется Python 3.10+ и подключённая веб-камера.

```bash
git clone https://github.com/hlpne/monkeys.git
cd monkeys
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Запуск

```bash
python main.py --mirror
```

Если используется не первая камера:

```bash
python main.py --camera 1 --mirror
```

Полный список параметров:

```bash
python main.py --help
```

## Управление

| Клавиша | Действие |
| --- | --- |
| `0` | Автоматическое распознавание |
| `1` | Love / finger heart |
| `2` | Scared / mouth open |
| `3` | Idea / finger up |
| `4` | Sneaky / closed grin |
| `Q` или `Esc` | Выход |

## Параметры камеры

- `--camera` — индекс камеры, по умолчанию `0`;
- `--width` и `--height` — размер каждого блока окна;
- `--backend` — `auto`, `dshow`, `msmf` или `any`;
- `--set-resolution` — запросить выбранное разрешение у драйвера камеры;
- `--mirror` — отразить изображение с камеры по горизонтали.

## Примечание

Изображение с камеры обрабатывается локально и никуда не отправляется.
