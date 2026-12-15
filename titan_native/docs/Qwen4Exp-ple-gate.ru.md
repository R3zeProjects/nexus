# E-QWEN4-PLE-GATE · четыре потока перед свёрткой

Это вычисление **одной позиции** профиля [Qwen4Exp](Qwen4Exp-map.ru.md).
Состояние четырёх потоков (hidden) передаёт вызывающий код. Здесь нет
предыдущих блоков, причинной свёртки, остаточного сложения или генерации.

## C++ · `titan/ple_gate.hpp`

`gate(store, token, hidden, previous, arithmetic, weight_bytes, stop)`
требует ровно 8192 конечных float32 по порядку потоков (4 × 2048).
Вызывающий код отвечает за то, что состояние относится к модели и позиции
`token`. История `previous` — не более двух ID по возрастанию позиции,
не история свёртки. Возвращаются 16 адресов, четыре коэффициента `gates`,
два собственных вектора `gated` и `normalized` по 8192 значения,
выполненный режим проекций и логический объём весов.

Основа — [те же проекции](Qwen4Exp-ple-project.ru.md); параметр
`Arithmetic::ordered64` (по умолчанию) или `Arithmetic::scalar074`
меняет **только** произведения проекций. Дополнительно обязательны
`qwen4exp.attention.layer_norm_rms_epsilon` (float32, 1e-6) и три
одномерных тензора F32 по 8192 элемента: `blk.1.ple_norm_key.weight`,
`blk.1.ple_norm_query.weight`, `blk.1.ple_norm_conv.weight`.
Последний используется **до** свёртки. Иные тензоры `blk.1.ple_norm_*`
не интерпретируются. Лимит весов по умолчанию и минимум — 14 517 760
байт (14 419 456 + 3 × 8192 × 4). Это не RSS и не физический I/O.

Каждый поток нормализуется отдельно. Как в
[графе 0.7.4](https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/nexus_llama/src/models/qwen4exp.cpp#L1570-L1597):

1. `k = RMSNorm(key) * norm_key`, `q = RMSNorm(hidden) * norm_query`.
   Квадраты в float32, сумма в float64, среднее в float32, затем epsilon.
2. `s = sum(k*q) * (1/sqrt(2048))`. Произведения float32, сумма float64
   с преобразованием в float32 до масштабирования.
3. `g = sigmoid(sign(s) * sqrt(max(abs(s), 1e-6)))`, при нуле `g=0.5`.
4. `gated = value * g`, один общий value для всех потоков.
   `normalized = RMSNorm(gated) * norm_conv`.

Размер hidden, конечность значений, профиль нормализации, лимиты и
совместимость проекций проверяются до чтения весов. Ошибка возвращается
без частичного вектора: например, `invalid_ple_hidden`, `nonfinite_input`,
`invalid_ple_norm`, `weight_limit`, `nonfinite_weight`,
`nonfinite_accumulator`, `cancelled`. Проверки `PLE.D01…D03` покрывают
оба режима, знаки и ноль, малую ненулевую величину, группировку потоков,
лимиты, неверные дескрипторы, отказ в конце чтения, переполнение и
независимость результата от времени жизни Store.
