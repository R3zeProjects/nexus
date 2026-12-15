# E-QWEN4-VOCAB · точные ID и байты на закреплённом словаре

Подтверждена только токенизация Qwen4Exp. Прогон не читал веса и не
вычислял logits или продолжение текста. Базовый контракт
[Q4V](../../titan_native/docs/Qwen4Exp-vocab.ru.md).

## Закреплённые входы

- [Файл Qwen4Exp Q5_K_M](https://huggingface.co/Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF/tree/f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c):
  только первые 11 007 328 байт; исходная длина 40 877 348 704.
  SHA-256 префикса
  `4e6bb9e80917f69b7fe903f6e897a35749cf70c8b1385897e37d826e326db672`.
  [Карта](../../titan_native/docs/Qwen4Exp-map.ru.md) описывает границы.
- Stock [v0.7.4](https://github.com/R3zeProjects/nexus/commit/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b):
  exact source `ca8ba5dcb3c320b23a0d600673d9ead735b5af7b`, локальная
  Release сборка CPU x86-64 AVX2, GCC 14.2. Старому backend
  передана копия тех же метаданных с нулём дескрипторов тензоров.
- Новый C++ словарь получал исходный неизменный заголовок через
  тестовый `SourceV1`, который не может выйти за длину префикса.
  Последний прочитанный байт находится до смещения 11 007 308,
  перед выравниванием, а Qwen2 явно отклоняет тот же каталог.
  Оба пробника оперировали 248 320 ID. Это не сравнение разных
  поколений модели или общего backend.

## Паритет и микрозамер

21 вход, каждый проверен в literal и явном all: **42/42** последовательности
и **398/398** ID совпали, вместе с полными показанными и скрытыми байтами.
Есть Hindi/Bengali marks, прямые обычные токены без merge цепочки, рендеринг
обоих режимов, NUL, emoji, пробелы, управляющие маркеры и пустой ввод.
Примеры с подставленным `pre=qwen35` или `pre=qwen2` не входили в замер:
другая политика даёт другие ID даже на том же словаре.

Linux x86-64 6.18.64, AMD EPYC 9V74, CPU 5, GCC 14.2 Release.
Таймер вокруг encode и обоих render после создания словаря; запись JSON,
чтение заголовка, загрузка словаря и запуск процесса вне интервала.
Два чередующихся блока по 64 повтора на вход и режим.

| Путь | Наблюдений на сторону | Медиана encode + 2 render |
|---|---:|---:|
| Q4V | 5 376 | 2,433 мкс |
| Stock v0.7.4 | 5 376 | 4,507 мкс |

Это микрозамер **словари уже в памяти**, на малом повторяемом корпусе.
Не оценка p95, RSS, загрузки, I/O весов, полного запроса или генерации.
[JSON с ID, байтами, хешами пробников и медианами](../../benchmarks/engine_qwen4_vocab/result-cpu.json).

## Как повторить

Нужны локальный префикс с указанным SHA, Release сборка Engine
(`NEW`, исходники в `ENGINE`) и проверенный CPU build exact v0.7.4
(`OLD`, исходники в `SRC74`). В `benchmarks/engine_qwen4_vocab`:

~~~sh
c++ -std=c++23 -O3 -Wall -Wextra -Werror -I"$ENGINE/titan_native/include" \
  qwen4_header.cpp -Wl,--start-group "$NEW"/lib*.a -Wl,--end-group \
  -pthread -o "$CANDIDATE"
c++ -std=c++17 -O3 -Wall -Wextra -Werror \
  -I"$SRC74/nexus_llama/include" -I"$SRC74/nexus_llama/ggml/include" \
  stock074_vocab.cpp -Wl,--start-group \
  "$OLD/src/libllama.a" "$OLD/ggml/src/libggml.a" "$OLD/ggml/src/libggml-cpu.a" \
  "$OLD/ggml/src/libggml-base.a" "$OLD/vendor/hash/libvendor-hash.a" \
  -Wl,--end-group -ldl -lm -pthread -fopenmp -o "$REFERENCE"
flock /tmp/nexus-fafnir-benchmark.lock python3 -IB run.py \
  --header "$PINNED_PREFIX" --candidate "$CANDIDATE" --stock "$REFERENCE" \
  --cpu "$CPU" --repeats 64 --out "$REPORT"
~~~

В каталоге результата создаётся только копия vocab-only и JSON. Используйте
новый каталог. Без `--repeats` скрипт подтверждает паритет, не выдавая
сопоставленных таймингов. Стандартные группы установленного CLI и отрицательные
проверки воспроизводятся отдельно по контракту. Полный GGUF, сеть и
Jinja для этого повторения не нужны.
