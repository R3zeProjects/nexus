# E-S25-Q4-ORDERED-AB · отдельный эксперимент, не runtime

`trial.patch` — материал стенда. Он не применён к рабочему worker
0.8.46, не добавляет Swift/Python/CLI API и не меняет engine, другие
пакеты или версии. Не применять его в рабочем checkout. В архиве
нет GGUF либо диагностического исполняемого файла. Ничего скачивать
не нужно, если уже есть веса и сборки из [приёмки](../README.ru.md).

## Воспроизведение

Требуются Git, CMake, GCC 13+, Python 3.11+, Linux x86-64.
Зафиксировано с GCC 14.2.0, CMake 4.5.1. Используйте тот же toolchain
для совпадения SHA и один видимый свободный логический CPU.

```sh
ROOT=$(git rev-parse --show-toplevel)
B="$ROOT/benchmarks/s25_real_qwen25/q4_ordered"
D=$(mktemp -d)
BASE=e286e06599fe2fde0dcf01251a813390f6c96600
git worktree add --detach "$D/src" "$BASE"
test "$(git -C "$D/src" rev-parse HEAD:titan_native)" = c9db7cef583efb71dad8863b5171e74d53b33770
git -C "$D/src" apply --check "$B/trial.patch"
git -C "$D/src" apply "$B/trial.patch"
cmake -S "$D/src/titan_native" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$D/build" --target nexus-titan nexus-s25-q4-ordered-micro --parallel 3
TRIAL="$D/build/nexus-titan"
MICRO="$D/build/nexus-s25-q4-ordered-micro"
TRIAL_SHA=$(sha256sum "$TRIAL" | cut -d' ' -f1)
MICRO_SHA=$(sha256sum "$MICRO" | cut -d' ' -f1)
python3 -I -B "$B/run.py" --model "$QWEN_GGUF" \
  --worker "$NEXUS_046_WORKER" --trial "$TRIAL" --trial-sha256 "$TRIAL_SHA" \
  --public074 "$NEXUS_074_WORKER" --raw074 "$NEXUS_074_REFERENCE" \
  --micro "$MICRO" --micro-sha256 "$MICRO_SHA" \
  --cpu 4 --repeats 3 --out "$D/result.json"
```

Переменные worker должны указывать на четыре **разные** сборки:
установленный 0.8.46, частный trial, публичный 0.7.4 и прямой CPU
reference 0.7.4. Пины предыдущего этапа не подменять компилированными
приблизительными сборками. `run.py` проверяет SHA сам.
`nexus-s25-q4-ordered-micro --synthetic` проверяет битовую
эквивалентность и ошибки без реальных весов.

## Контракт частного варианта

Runner выставляет `NEXUS_QCPU_Q4_ORDERED_TRIAL=1` только для
дочернего процесса private worker. Без ключа исполняется прежний
reference; неизвестное значение или неподходящий профиль
отклоняются явно. Выбор касается только матриц блоков GGUF
code 2 (Q4_0). Embedding, Q8_0 LM head и прочие тензоры сохраняют
прежний обязательный маршрут, не являются fallback после ошибки.

Общий `Store::read` и прежний декодер `q4::decode` остаются прежними.
Перед матрицей проверены FENV, геометрия, окно и конечность входа,
на каждом блоке сохранена проверка stop. Обрабатываются прежние
сдвиги чанк/строка, вес и активация умножаются в binary64,
накопление в том же порядке колонок, один round-to-F32 на строку.
Частный TU собирается с `-ffp-contract=off`, без `fast-math`.
Никакого нового глобального reducer или vector/kernel route.

## Интерпретация результатов

1. Синтетика и две настоящие матрицы подтверждают битовое равенство
   выходов. Отдельная ограниченная micro-проба распаковки и редукции
   берёт до 4096 реальных Q4_0 блоков на матрицу. Она не включает
   чтение файлов и не является разбивкой времени модели.
2. Native raw .46/проба: JSON каждого final массива logits совпадает
   побайтно. Прямой raw 0.7.4 служит проверкой входных/выходных ID
   и байтов, не получает роль публичного wall baseline.
3. Только текстовый one-shot используется для wall/RSS.
   Внутри каждой нагрузки есть stock/stock A/A и три пары stock/trial,
   публичный .074 прогнан в каждом цикле. Точный порог в raw JSON:
   все wall-пары должны обойти больший из 10% и максимальной
   зарегистрированной дельты A/A, CPU-время не ухудшаться, RSS
   расти не более чем на 1 МиБ. Малый A/A — контроль шума, не
   доверительный интервал. Никакие выбросы не выбрасываются.

[Результат и ограничения](../../../docs/benchmarks/2026-12-15-engine-a-s25-q4-ordered-ab.ru.md)
· [Сырые данные](result-046-cpu.json).
