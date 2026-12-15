# Сопоставление с официальным engine 0.8.52 · только чтение

На проверенном [исходном engine](https://github.com/R3zeProjects/nexus/tree/df6e6e07b7d0854ce2289e670392f4fb2688e4b3)
версия 0.8.52. E-S25, E-S25-API и E-S25-INTEGRATE приняты.
E-NEXT-CHAT выполняет другой агент (+2); его код/частные задачи не
брали. Наш benchmark стартует из engine-a 0.8.46 на
`8d91cfe5ae001eb1a056d6689ddced5e439f6baf`. Ни один из этих статусов
или upstream-исходников не менялся этой проверкой.

## Совместимость по исходникам, не новый бенч

На обеих линиях одинаковы git blobs для следующих S25 файлов:

| Файл | Blob |
|---|---|
| `titan_native/src/qcpu.cpp` | `6ab23b780621594e45ff341bda1ff167f743ffbd` |
| `titan_native/src/q4.cpp` | `5017c32220bb87ea0a6f88e9eaa3e59228d2ca04` |
| `titan_native/src/packed_layout.hpp` | `3b29b29e93a939a202187c01367bbd059b4bc1ee` |
| `titan_native/app/qcpu_service.cpp` | `1875f8d01627f37b33b30d79f8e3a4587060e235` |
| `titan_native/include/titan/qcpu.hpp` | `f735c21897aa755034fe03e3d37780f738cfe171` |
| `nexus_simple/qwen2_cpu.py` | `1745a6c016dd5cb6007f5660c6a7ad675bc244ff` |

В .52 native main маршрутизирует `--qwen2-decode-text` и
`--qwen2-decode-ids` в те же публичные обработчики. Штатный
текстовый контракт literal UTF-8/length|eos/bytes|text сохранён.
Общий `numeric.cpp` .52 **не** идентичен .46. Его новые fast gates
проверяют архитектуру `llama`, `ordered` и F32 код 0 или K коды
10–14. Для выхода дополнительно требуется имя `output.weight` и
отсутствие токена с возможностью отмены. Этот набор условий не
выполняется для `qwen2` decoder-матриц GGUF code 2.
Это статический вывод об области пути, не запуск бинарника .52.
Для .52 **NOT RUN**: отдельные runtime smoke, bitwise и замеры CPU/RSS.

## Что показывают отчёты Fafnir и что не переносят

| Отчёт | Модель, контроль и вывод для этого B |
|---|---|
| [E-PERF-F32](https://github.com/R3zeProjects/nexus/blob/df6e6e07b7d0854ce2289e670392f4fb2688e4b3/docs/benchmarks/2026-12-15-engine-f32.ru.md) | TinyStories Llama 15M, два коротких входа, CPU AMD EPYC 9V74, сравнение F32 ordered с S24. Сообщает меньшую медиану повторного resident запроса, но всё ещё проигрывает их Hero 0.7.4. Qwen не измерялся. |
| [E-PERF-KDOT](https://github.com/R3zeProjects/nexus/blob/df6e6e07b7d0854ce2289e670392f4fb2688e4b3/docs/benchmarks/2026-12-15-engine-kdot.ru.md) | TinyStories с шестью заменёнными матрицами K, контроль предыдущего F32. Улучшение CPU на проекциях не переносится на запрос; отдельные хвосты p95 ухудшились. Qwen code 2 не кандидаты этого среза. |
| [E-PERF-LLAMA-HEAD](https://github.com/R3zeProjects/nexus/blob/df6e6e07b7d0854ce2289e670392f4fb2688e4b3/docs/benchmarks/2026-12-15-engine-llama-head.ru.md) | F32-голова Llama, независимые SSE2 дорожки строк, `--serve-v1` без live stop. Сообщает снижение resident-медианы против .44 F32/KDOT, не p95 или `TitanSession`. Наша проба — Q4_0 decoder-матрицы, не F32 голова. |

Там другой процессор и собственный Hero AVX2 worker, запуск после
ready плюс повторный resident запрос. Здесь Intel Xeon 8370C,
официальный Qwen2.5 Q4_0 и native one-shot от spawn до exit, с
иной закреплённой сборкой Hero. **Переносить проценты нельзя.**
Их доказательство порядка суммирования или четырёх независимых
дорожек полезно для отдельной гипотезы; работ F32, KDOT или
Llama-head здесь не дублировали.
