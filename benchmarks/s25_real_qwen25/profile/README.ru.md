# E-S25-PROFILE-QWEN25: локальный измерительный стенд

Стенд не меняет S25, CLI, wheel или worker. `instrument.patch` — данные
бенча, а не патч для основной ветки. Применять **только** в отдельной
временной копии. Пробу не устанавливать, не класть в релиз и не
использовать на пользовательских запросах: она печатает входные ID
небольшого открытого корпуса в stderr. Реальные веса в Git и архив
не входят, скрипт ничего не скачивает.

## Воспроизведение

Нужны тот же Q4_0 GGUF (пин в [первом прогоне](../README.ru.md)),
**установленный** Linux worker engine-a 0.8.46, публичный CPU
`nexus-engine` 0.7.4 (тот же pinned SHA и сборка, не прямой драйвер),
Python 3.11+, Git, CMake и GCC 13+. Прогон использует штатный GCC Release
без переопределения флагов.

```sh
ROOT=$(git rev-parse --show-toplevel)
B="$ROOT/benchmarks/s25_real_qwen25/profile"
TMP=$(mktemp -d)
BASE=fd52b26e9263cc9c3f5b25bad2393d570fd0852e
git worktree add --detach "$TMP/src" "$BASE"
test "$(git -C "$TMP/src" rev-parse HEAD:titan_native)" = c9db7cef583efb71dad8863b5171e74d53b33770

cmake -S "$TMP/src/titan_native" -B "$TMP/stock" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$TMP/stock" --target nexus-titan --parallel 3
cmp "$TMP/stock/nexus-titan" "$NEXUS_046_WORKER"

git -C "$TMP/src" apply --check "$B/instrument.patch"
git -C "$TMP/src" apply "$B/instrument.patch"
cmake -S "$TMP/src/titan_native" -B "$TMP/probe" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$TMP/probe" --target nexus-titan --parallel 3
cp "$TMP/probe/nexus-titan" "$TMP/nexus-titan-s25-profile"
PROBE_SHA=$(sha256sum "$TMP/nexus-titan-s25-profile" | cut -d' ' -f1)

python3 -I -B "$B/run.py" --model "$QWEN_GGUF" \
  --worker "$NEXUS_046_WORKER" --probe "$TMP/nexus-titan-s25-profile" \
  --probe-sha256 "$PROBE_SHA" --public074 "$NEXUS_074_WORKER" \
  --cpu 4 --repeats 3 --out "$TMP/profile.json"
```

Используйте свободный видимый CPU. В зафиксированном прогоне пробу
собрали GCC 14.2.0, CMake 4.5.1. Её точный SHA, SHA прочих исполняемых
файлов, данных и входов к стенду находятся в [сырых данных](result-046-cpu.json).
Одинаковый toolchain важен для воспроизведения SHA, один и тот же CPU и
лимиты важны для воспроизведения сравнения. Старый прямой harness
использован только как ранее проверенное свидетельство ID токенизации
публичного пути; его wall в новые замеры не подставляется.

## Что считает проба

- Меняет только диагностическую копию qcpu и её клиент открытого
  `Store::attach`. Тот же `ModelSource` владеет дескриптором и тот же
  `catalog::File` обслуживает чтения и проверку. Пул окон, математика,
  layout, выбор токена и выходной кадр неизменны. Установленный
  worker ничего нового не печатает.
- Prefill: все позиции префикса, включая проекцию и выбор **первого**
  сгенерированного ID на последней позиции. Decode: следующие две
  позиции в этом тесте, каждая с выбором ID. Открытие файла и каталог,
  словарь/кодирование, план, KV-init, финальные проверки источника,
  рендер и публикация стоят снаружи этих фаз.
- Внутри графа `row`, `block_q4_0`, `block_other` и `output` —
  непересекающиеся крупные вызовы. Их время включает работающий внутри
  Store, распаковку и накопление; `File::read` и `File::verify` уже
  входят в это время и **не суммируются** с ним. Вклад распаковки
  отдельно от операций накопления в данном прогоне не измерен.
- `read_bytes` — сумма размеров успешно прочитанных источником
  span, включая повторные чтения. `read_calls` и `verify_calls` —
  вызовы провайдера, не счётчики ядерных syscalls. Это не страницы,
  уникальные байты модели или физический дисковый I/O.
- Runner сверяет полные кадры stdout stock/probe, ID на входе и
  выходе, байты продолжения, режим публичного 0.7.4 и три отказа.
  Разность wall stock/probe показывает фактическое расхождение пар
  вместе с шумом хоста; не поправка для внутренних таймеров. Подробный
  вывод и границы результата — в
  [отчёте](../../../docs/benchmarks/2026-12-15-engine-a-s25-profile-qwen25.ru.md).
