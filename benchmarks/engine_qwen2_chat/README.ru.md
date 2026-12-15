# Однократный Qwen2.5 chat: воспроизводимый Linux CPU A/B

Один локальный [Qwen2.5-0.5B-Instruct Q4_0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67),
428 730 208 байт, SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
Ни одна команда не скачивает и не перепаковывает модель.

Соберите и установите S26 и S25 из закреплённых ревизий в разных
каталогах, с GCC 14.2, Release, без подмены опций. Старая сборка —
точный [v0.7.4](https://github.com/R3zeProjects/nexus/commit/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b).
Пусть `SRC74` указывает на корень старого checkout, а `B74` на свежий
каталог его сборки:

~~~sh
cmake -S "$SRC74/nexus_llama" -B "$B74" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_NEXUS=ON -DLLAMA_NEXUS_CORE=ON \
  -DLLAMA_NEXUS_SIMPLE_BINDINGS=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF \
  -DGGML_OPENMP=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_BLAS=OFF \
  -DGGML_BACKEND_DL=OFF
cmake --build "$B74" --target nexus-engine --parallel 3
c++ -std=c++17 -O3 -Wall -Wextra -Werror \
  -I"$SRC74/nexus_llama/include" -I"$SRC74/nexus_llama/ggml/include" \
  stock_vocab.cpp -Wl,--start-group \
  "$B74/src/libllama.a" "$B74/ggml/src/libggml.a" "$B74/ggml/src/libggml-cpu.a" \
  "$B74/ggml/src/libggml-base.a" "$B74/vendor/hash/libvendor-hash.a" \
  -Wl,--end-group -ldl -lm -pthread -fopenmp -o "$VOCAB74"
~~~

Вспомогательный `stock_vocab.cpp` проверяет только входные ID старого
backend с `vocab_only=true`; не подменяет публичный legacy CLI в
измерениях. Зафиксируйте SHA-256 всех четырёх исполняемых файлов.
Выходной файл должен отсутствовать:

~~~sh
flock /tmp/nexus-fafnir-benchmark.lock python3 -IB run.py \
  --model "$MODEL" --candidate "$S26_BIN" --previous "$S25_BIN" \
  --legacy "$B74/bin/nexus-engine" --stock-vocab "$VOCAB74" --stock-source "$SRC74" \
  --candidate-sha "$S26_SHA256" --previous-sha "$S25_SHA256" \
  --legacy-sha "$BIN74_SHA256" --stock-vocab-sha "$VOCAB74_SHA256" \
  --candidate-source "$S26_COMMIT" --previous-source "$S25_COMMIT" \
  --cpu "$CPU" --repeats 3 --out "$REPORT"
~~~

Квалификация сверяет входные ID на одном явном system, затем все три
пути должны дать тот же выходной ID и байты. Для контрольного S25
передаются уже оформленные явные ID, а не S25 literal с другой
длиной префикса. У S26 запрошен `length`, у v0.7.4 же всё равно
работает EOG. Если он встретится или не совпадут префикс/ответ,
сравнение не принимается.

Первые процессы греют страницы и проверяют ответы; они не входят
в медиану. По три измерения на путь, чередование порядка, один CPU.
Меряется время нового процесса до выхода, включая загрузку, проверку,
prefill и одно предсказание; это не TTFT и не физический cold-start.
Операционные политики контекста/отображения отличаются. RSS — внешний
`wait4`; не путать с логическим окном или рабочим бюджетом. Не выводить
p95, общий рейтинг качества, преимущества GPU или сравнение с
Qwen4Exp по трём повторениям.

### Фазы кандидата отдельно

`stages.cpp` — диагностический пробник, не публичный CLI. Свяжите его
с локальными Release-архивами кандидата (`BUILD26`), запускайте под
тем же ограничением CPU:

~~~sh
c++ -std=c++23 -O2 -Wall -Wextra -Werror -I ../../titan_native/include stages.cpp   -Wl,--start-group "$BUILD26"/lib*.a -Wl,--end-group -pthread -o "$STAGES26"
flock /tmp/nexus-fafnir-benchmark.lock taskset -c "$CPU" "$STAGES26" "$MODEL"
~~~

Числа wall/CPU в миллисекундах, ожидаются 21 позиция и ID 19.
Складывать их с основным A/B или вычитать их из медианы нельзя.
