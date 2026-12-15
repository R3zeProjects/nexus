# E-S25-REAL-QWEN25 · воспроизводимый локальный прогон

Нужно разрешённое локальное присутствие одного
[Qwen2.5-0.5B-Instruct Q4_0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_0.gguf):
428 730 208 байт, SHA-256
`7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
Весов в репозитории и пакетах нет. Ни скрипт, ни команды ниже их не
скачивают. Используйте отдельную рабочую директорию, а не каталог Git.

## Сборки

- Установленный engine-a 0.8.46, code
  `5f30198b99c11edfbfa7778caaadb573d4f893df`. Native worker
  `09677820772729dc5226a333efa18c7066cdc2baf2e651a572deb67b9fcbe971`.
  Wheel `60f4ce0bab67fd39ccc93b1b657aa05ec915915c8b9ac3f084f73006e2a86e4c`,
  отдельный чистый venv Linux x86-64.
- Nexus 0.7.4: исходники того же репозитория
  `ca8ba5dcb3c320b23a0d600673d9ead735b5af7b`. Публичный
  `nexus-engine` и отдельный probe, связанный с тем же stock API.
- Независимая
  [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/d9ff34d6f8979c4654180252287d425a8701cd65)
  `d9ff34d6f8979c4654180252287d425a8701cd65`. Тот же исходник probe,
  связан с неизменёнными upstream библиотеками.
- GCC 14.2, Release, Linux x86-64. Сборки reference на одном CPU
  могут включить доступные ему инструкции (`GGML_NATIVE=ON`);
  с иной архитектурой не требуйте тот же SHA исполняемого файла.

Пусть `SRC74` указывает на `nexus_llama` из версии 0.7.4, `SRCUP` —
на корень закреплённого upstream checkout, а `B74`/`BUP` — отдельные
каталоги результатов. Не изменяйте исходники в checkouts. Использованные
опции CMake:

```sh
cmake -S "$SRC74" -B "$B74" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_NEXUS=ON -DLLAMA_NEXUS_CORE=ON -DLLAMA_NEXUS_SIMPLE_BINDINGS=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_BLAS=OFF \
  -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF
cmake --build "$B74" --target nexus-engine --parallel 4
cmake -S "$SRCUP" -B "$BUP" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_BLAS=OFF \
  -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF
cmake --build "$BUP" --target llama --parallel 3
```

Соберите один и тот же `reference.cpp` против каждой из библиотек
(не смешивайте заголовки и файлы .a разных ревизий). Для исходника и
каталога сборки `SRC`/`BUILD` соответственно:

```sh
g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -I"$SRC/include" -I"$SRC/ggml/include" reference.cpp \
  "$BUILD/src/libllama.a" "$BUILD/ggml/src/libggml.a" \
  "$BUILD/ggml/src/libggml-cpu.a" "$BUILD/ggml/src/libggml-base.a" \
  -ldl -lm -pthread -o "$PROBE"
```

После проверки SHA-256 локальных исполняемых файлов:

```sh
python3 -IB run.py --model "$MODEL" --worker "$WORKER" \
  --public074 "$B74/bin/nexus-engine" --public074-sha256 "$SHA_PUBLIC74" \
  --reference074 "$PROBE74" --reference074-sha256 "$SHA_PROBE74" \
  --upstream "$PROBEUP" --upstream-sha256 "$SHA_PROBEUP" \
  --python046 "$VENV46/bin/python" --cpu "$CPU" --repeats 3 --out "$REPORT"
```

## Границы сравнения

Три коротких буквальных префикса, по три greedy-предсказания. Это
продолжения текста, а не качество чата. Совпадение ID входа, выходных
ID и байтов проверяется **до** приёма пары в замер. Публичный
0.7.4 может распознавать управляющие токены и останавливаться на EOG;
его результат принимается только если в этом случае маршрут
эквивалентен raw, число позиций совпало и EOG не встретился.
API-probe не добавляет специальных токенов, не останавливается по
EOG и вручную выбирает первый максимум. Неясная сопоставимость
явно выдаётся как NOT RUN для замера этой пары.

План: новый процесс на каждый вызов, один и тот же CPU через taskset,
одни байты GGUF, F32 KV, без переиспользования и перепаковки в
сравниваемых ветках. Модель уже участвовала в проверках SHA и
квалификации, поэтому это **не физический cold-start**. Внешний
wall-clock измеряется от запуска до выхода (включает загрузку).
RSS — максимум процесса от Linux wait4; запланированный объём KV,
способ загрузки и резидентность могут различаться. В S25 счётчики
prefill/decode — позиции, не время. Внутренние таймеры .074/probe и
время вызова Python-обёртки приводятся отдельно, не подставляются
в отношение внешних времён. /proc I/O даёт наблюдение этого прогона
с его page cache, не количество байтов, прочитанных моделью.

Проверка Python выполняется в установленном venv, а не из исходников.
EOS и буквальные маркеры тестируются отдельно; отсутствие EOS на
коротком префиксе не доказывает раннюю остановку. Ограничение веса на
байт ниже необходимого должно быть отвергнуто до вычисления ответа.
GPU, VRAM, Windows, чат, длинный контекст и качество модели целиком
не измеряются.
