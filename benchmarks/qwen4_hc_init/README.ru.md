# Проверка HC-init · точные CPU операции Hero v0.7.4

Это офлайн функциональная проверка. Стенд создаёт маленький GGUF и
считает независимые значения строк Q5_K. Эталон на исходном CPU ggml
выполняет `GET_ROWS → RESHAPE → REPEAT_4D` для одного ID.
Установленный `nexus-titan --qwen4-hc-init` читает ту же синтетику.
Обученных весов, загружаемых файлов, полной модели Hero, смены default,
аппаратного ускорителя и замеров здесь нет.

Требуются Linux x86-64, GCC 13+, CMake и Python 3.11+. `HERO` должен
указывать на чистое дерево точного коммита
`ca8ba5dcb3c320b23a0d600673d9ead735b5af7b`, не на произвольный
`main`. Статические библиотеки CPU собираются из его `nexus_llama`.
В [result-074.json](result-074.json) зафиксирован `GGML_NATIVE=ON`;
это не сравнение скоростей разных ISA.

```sh
ROOT=$(git rev-parse --show-toplevel)
WORK=$(mktemp -d)
git worktree add --detach "$WORK/hero" ca8ba5dcb3c320b23a0d600673d9ead735b5af7b
HERO="$WORK/hero"
cmake -S "$HERO/nexus_llama" -B "$WORK/hero-build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON -DGGML_CPU=ON -DGGML_OPENMP=OFF \
  -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build "$WORK/hero-build" --target ggml ggml-cpu ggml-base --parallel 3
cmake -S "$ROOT/titan_native" -B "$WORK/native" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$WORK/native" --target nexus-titan --parallel 3
cmake --install "$WORK/native" --prefix "$WORK/install"
BIN="$WORK/install/bin/nexus-titan"
# Запишите SHA сразу после собственной сборки. Для готового артефакта
# укажите отдельно проверенный опубликованный SHA вместо вычисленного.
BIN_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
python3 -I -B "$ROOT/benchmarks/qwen4_hc_init/verify_074.py" \
  --hero-root "$HERO" --hero-build "$WORK/hero-build" --worker "$BIN" --worker-sha256 "$BIN_SHA"
```

Сценарий проверяет идентичность исходников Hero, параметры его CPU
сборки и SHA точного worker, записывает SHA архивов, эталона и всех
синтетических входов, сверяет биты обоих окон. Дополнительный smoke
установленной команды:
`python3 -I -B titan_native/tests/qwen4_hc/process.py "$BIN" behavior`
и та же команда с `rejects`.

SHA256 проверенного worker
`39cfea869304d854f7ed15e327958b5a7f79f9a646ae24647edd675a57b61f10`.
При окне 176 и при окне 1 МиБ совпали 32768/32768 выходных слов.
Это вход первого слоя, не внимание, PLE, MoE, полная модель, память,
скорость или качество.
