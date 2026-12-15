# E-QWEN4-PLE-RESIDUAL · остаточное сложение одного шага

Это отдельный C++-примитив для PLE слоя 1, не режим worker и не полный
инференс. Он не читает веса, не вызывает [GATE](Qwen4Exp-ple-gate.ru.md)
или [CONV](Qwen4Exp-ple-conv.ru.md) самостоятельно и не меняет состояние.

## C++ · `titan/ple_residual.hpp`

`residual(hidden, gated, activated, stop)` принимает три вектора
ровно по 8192 конечных float32 каждый (4 потока × 2048 координат).
`hidden` — вход PLE, `gated` — соответствующее поле результата GATE,
`activated` — выход CONV **после** SiLU. Все три массива должны относиться
к одной позиции, одной модели и одному порядку потоков. Нет неявного
broadcast, подстановки history или повторного вызова.

Два последовательных результата float32, как в
[графе Qwen4Exp 0.7.4][graph]:

1. `mix = gated + activated`;
2. `out = hidden + mix`.

Первая сумма округляется перед второй. Это **не** `(hidden + gated) + activated`
и не однократное округление трёх слагаемых. Например, при
`hidden=1, gated=16777216, activated=-16777216` результат 1, а не 0.
Отдельный результат не меняет и не заимствует память входов. Требуется
штатная среда float32 (round-to-nearest, без FTZ/DAZ). Неверные размеры
возвращают `invalid_ple_residual_shape`, NaN/Inf — `nonfinite_input`,
переполнение любой суммы — `nonfinite_accumulator`. Отмена, отклонённая
среда или ошибка выделения памяти также не возвращают частичный вектор.
В тестах `PLE.F01…F03` отдельно проверяются знак нуля, субнормальные
значения, ошибочные размеры, отмена и переполнение первого/второго сложения.

## Сверка скалярной арифметики 0.7.4

Соберите цель `test_ple_residual` стандартной Release-сборки Linux x86-64.
`TEST_BIN_SHA256` должен быть проверенной суммой **этой тестовой сборки**,
не установленного `nexus-titan`. Исходники эталона нужны локально,
без скачивания весов.

```sh
WORK="$(mktemp -d)"
git archive ca8ba5dcb3c320b23a0d600673d9ead735b5af7b nexus_llama/ggml | tar -C "$WORK" -xf -
python3 -IB titan_native/tests/ple/compare_residual_074.py \
    --ggml-source "$WORK/nexus_llama/ggml" \
    --candidate "$BUILD/test_ple_residual" --sha256 "$TEST_BIN_SHA256"
```

Сценарий проверяет SHA-256 `binary-ops.cpp` и `common.h`. Компилируются
закреплённые `op_add`, непрерывный F32-цикл из [binary-ops.cpp][ops]
и F32→F32 identity; два вызова цикла соединены в порядке графа. Никаких
других слоёв, квантования или приложения 0.7.4 целиком. На восьми
синтетических тройках совпали побитово **65 536/65 536** выходных слов;
независимая формула также совпала. Альтернативный порядок сложений
меняет 3189 слов на той же нагрузке. Это не число независимых примеров
модели. Полные веса, реальная генерация, скорость, RSS, VRAM, качество
и физический I/O — NOT RUN.

[graph]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/nexus_llama/src/models/qwen4exp.cpp#L1638-L1643
[ops]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/nexus_llama/ggml/src/ggml-cpu/binary-ops.cpp#L9-L34
