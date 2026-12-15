# E-S25-Q4-ROWLANE-MICRO · отдельный Q4_0 microbench

Стенд не вносит изменений в `titan_native`, worker, API или пакет.
Нет inference/E2E запуска, веса и бинарники не входят в пакет.
База engine-a `5fc907fc9da433ec87458167c593959c8e2b90ea`;
текущий [preregistration](preregistration.json) был зафиксирован
до измерений. Для этого запуска SHA preregistration:
`a1f535b103d26bf502f1c2a23fad717dfded4495e82de60848daa5aec5b5bf76`.

## Воспроизведение

Требуются Git, GCC 13+, CMake для stock build, Python 3.11+ и
Linux x86-64 с SSE2. Для совпадения сборок использовались GCC 14.2.0
и CMake 4.5.1. Закреплённый Qwen2.5 Q4_0 и настоящий worker
engine-a 0.8.46 — из [real-model приёмки](../README.ru.md).

```sh
ROOT=$(git rev-parse --show-toplevel)
B="$ROOT/benchmarks/s25_real_qwen25/q4_rowlane"
D=$(mktemp -d)
BASE=5fc907fc9da433ec87458167c593959c8e2b90ea
git worktree add --detach "$D/ref" "$BASE"
cmake -S "$D/ref/titan_native" -B "$D/stock" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$D/stock" --target nexus-titan --parallel 3
bash "$B/build.sh" "$D/ref" "$D/stock" "$NEXUS_046_WORKER" "$D/micro"
MICRO="$D/micro/nexus-s25-q4-rowlane-micro"
MICRO_SHA=$(sha256sum "$MICRO" | cut -d' ' -f1)
"$MICRO" --synthetic
taskset -c 4 "$MICRO" --verify-real "$QWEN_GGUF"    # проверка без таймера
python3 -I -B "$B/run.py" --model "$QWEN_GGUF" --micro "$MICRO" \
  --micro-sha256 "$MICRO_SHA" --stock-worker "$NEXUS_046_WORKER" \
  --stock-build "$D/stock" \
  --prereg-sha256 a1f535b103d26bf502f1c2a23fad717dfded4495e82de60848daa5aec5b5bf76 \
  --out "$D/result.json" --run-micro
```

`build.sh` проверяет, что reference worker из stock build побайтно
совпадает с установленным. A вызывает настоящий stock
`numeric::matvec` из этих статических библиотек. B — частный
row-lane evaluator. S — скалярная версия evaluator для диагностики
разницы обвязок, **не** замена A. Тайминг native начинается только
после проверок SHA и exact preflight всех форм; `--synthetic` и
`--verify-real` код времени не вызывают.

## Exact контракт

Две пары SSE2 дорожек, одна дорожка на ряд, только четыре **полные**
строки внутри уже полученного окна. F32 деквантование из FP16-scale
и nibble, затем F64 произведение и сложение на каждом столбце
в прежнем порядке; без FMA или fast-math. Проверка FE исходным
`numeric::decode` остаётся у каждого FP16 масштаба. Явное packed
workspace SIMD — 80 байт, скалярная ветка — прежний Q4_0 блок
128 байт. Четыре распакованных блока не хранятся. Это не число
байт всего GCC stack frame или пикового RSS.

Не подходят ISA/opts, live stop token, граница окна или хвост
группы — требуется скалярный путь. При FE, неправильном
масштабе, неконечной сумме или F32 overflow tile не публикуется,
его SSE2 sticky flags восстанавливаются, replay идёт по тем же
байтам окна в исходном порядке ошибок **без повторного Store::read**.
Ошибки Store и отмена не переосмысливаются.

## Чтение результатов

16 whole pairs AB/BA на форму, один процесс и один Store, окно 1 МиБ,
четыре вызова в batch. Работает зафиксированная проверка A/A CPU ≤10%
и thread CPU/wall ≥0,90. PASS micro — обе FFN формы с ≥15% снижением
медианы thread CPU и положительными парными границами, attention
без >5% деградации, exact/ownership/failure проверки. Если noisy,
хранятся все наблюдения, но они **не допущены** к подтверждающему
интервалу или E2E. S имеет только четыре непарных отсчёта.
При n=16 nearest-rank p95 даёт максимум; оценка p95 как хвоста **NOT RUN**.

[Сырые данные](result-046-cpu.json)
· [Таблицы и границы результата](../../../docs/benchmarks/2026-12-15-engine-a-s25-q4-rowlane-micro.ru.md).
