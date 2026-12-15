# E-S25-Q4-DECODE-FE-ABC · измерение decode и FE

`trial.patch` — материал стенда, не часть runtime, сборки wheel или
наличия нового API. Применять **только** во временной копии. Worker
0.8.46 не изменён. Проба запускается только с лабораторным ключом,
отдельно от поставленного бинарника; не устанавливать её. Веса и
исполняемые файлы в стенд не входят, скрипт ничего не скачивает.

## Воспроизведение

Требуются Git, CMake, GCC 13+, Python 3.11+, Linux x86-64.
В записи GCC 14.2.0, CMake 4.5.1. Закреплённые веса и публичные CPU
worker .46/.74, raw 0.7.4 — из [приёмки](../README.ru.md).
Сверяйте CPU и пины, не используйте рабочий каталог для патча.

```sh
ROOT=$(git rev-parse --show-toplevel)
B="$ROOT/benchmarks/s25_real_qwen25/q4_decode_fe"
D=$(mktemp -d)
BASE=5f7041492c12f18452e6d42dbb970f9de6462c5f
git worktree add --detach "$D/src" "$BASE"
test "$(git -C "$D/src" rev-parse HEAD:titan_native)" = c9db7cef583efb71dad8863b5171e74d53b33770
git -C "$D/src" apply --check "$B/trial.patch"
git -C "$D/src" apply "$B/trial.patch"
cmake -S "$D/src/titan_native" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$D/build" --target nexus-titan nexus-s25-q4-fe-micro --parallel 3
TRIAL="$D/build/nexus-titan"
MICRO="$D/build/nexus-s25-q4-fe-micro"
TRIAL_SHA=$(sha256sum "$TRIAL" | cut -d' ' -f1)
MICRO_SHA=$(sha256sum "$MICRO" | cut -d' ' -f1)
python3 -I -B "$B/run.py" --model "$QWEN_GGUF" \
  --worker "$NEXUS_046_WORKER" --trial "$TRIAL" --trial-sha256 "$TRIAL_SHA" \
  --public074 "$NEXUS_074_WORKER" --raw074 "$NEXUS_074_REFERENCE" \
  --micro "$MICRO" --micro-sha256 "$MICRO_SHA" \
  --cpu 4 --repeats 3 --out "$D/result.json"
```

Команда `"$MICRO" --synthetic` проверяет равенство, FE и отказы без GGUF.
Проверенные hashes и все наблюдения — в [JSON](result-046-cpu.json).
До финальных wall+CPU измерений проводилась предварительная серия
только wall micro. Она не смешивается с финальными медианами.

## Что именно разделено

| Вариант | Раскрытие Q4_0 | Проверка FP environment |
|---|---|---|
| A | Штатный `q4::decode` | Внутри декодера на каждом блоке |
| B | Эквивалентное раскрытие, helper как в C | На каждом блоке |
| C | Тот же helper, что B | До matvec и после успешного окна Store, строго после прежней проверки cancel |

A/B/C идут через один исполняемый файл и один evaluator. В нём
все три используют прежний ordered callback с F32 operand и
binary64 mul+add, в прежнем порядке колонок, с конечностью суммы
на каждом значении, F32 overflow и round-to-F32 на строке.
Пользовательские reducers в частный evaluator не допускаются.
Оригинальный .46 измеряется отдельно от A. B→C лучше всего изолирует
частоту FE проверки; A→B меняет реализацию раскрытия, но не её
частоту. Никакого FMA, fast-math или глобального kernel route.

Runner выставляет `NEXUS_QCPU_Q4_FE_TRIAL=a|b|c` только в частном
дочернем процессе и только для decoder-матриц GGUF code 2.
Ключ отсутствует — штатный путь. Неверный ключ отклоняется явно.
Embedding, LM head и прочие форматы остаются на своём прежнем пути.
Внешний Source или allocator может на границе окна менять
FE/MXCSR; C не пропускает этот эффект. При одновременном cancel
или Storage error остаётся их прежний приоритет и нет частичной
матрицы или текстового результата. FE-проверка не исправляет
и не маскирует установленное вызывающей стороной состояние.

## Как читать результаты

- **Блоки:** до 4096 real Q4_0 блоков на матрицу, одно закрытое
  неизменяемое окно памяти, A/B/C измерены в 42 выборках с ротацией шести порядков.
  Wall/CPU указаны на один batch и нормированы из серии 32
  раскрытий; p95 — nearest-rank 40-е из 42 значений, не хвост
  времени модели. В этом интервале нет внешнего Source/allocator.
- **Matvec:** те же настоящие Q4_0 матрицы целиком через Store,
  42 отдельных запуска на mode, одинаковые F32 входы и окно;
  median/p95 отдельно от декодирования. Их строки не вычитать и
  не суммировать для оценки E2E.
- **E2E:** новый процесс на запрос, тёплые страницы, три пары на
  каждый префикс, A/A того же бинарника и Hero 0.7.4 baseline.
  Для такого числа повторов E2E p95 **NOT RUN**. CPU = user+system
  по wait4, RSS — пик процесса. Полные native raw logits .46/A/B/C
  проверяются отдельно и не входят в E2E время. Отдельный raw Hero 0.7.4 сверяет
  токены и байты, но не участвует в wall-таблице.
- Для дальнейшей приёмки C должен в **каждой** паре обойти и stock
  0.8.46, и B по wall на величину больше max(10%, A/A), по CPU
  улучшить каждый случай, по RSS остаться в пределах +1 МиБ к
  .46. Это заранее определённый контроль, не статистический
  интервал. Артефакт диагностики не включает вариант в продукт.

[Отдельные таблицы скорости и расходов](../../../docs/benchmarks/2026-12-15-engine-a-s25-q4-decode-fe-abc.ru.md).
