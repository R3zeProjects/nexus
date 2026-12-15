# E-DEFAULT / T-NATIVE-PERF: явный маршрут `nexus native`

**Новый путь пока выбирается только явными флагами.** Вызов без `--joined-*`
по-прежнему запускает старый `nexus-engine` через Flow/2. `nexus chat`,
`nexus ask`, память, Studio и отдельная команда `nexus joined` не меняются.
Здесь проверяется один ход Qwen2.5 на Linux x86-64 CPU, без истории,
потокового вывода, инструментов, GPU или полной генерации Qwen4Exp.

## Собрать один wheel и установить выбранный worker

Используется существующий [совместный комплект](TITAN-JOIN.ru.md), теперь с
явным флагом сборки `--native-s26`. Он принимает только два точных исходника:
[engine 0.8.57 · S26 gate/up](https://github.com/R3zeProjects/nexus/commit/8175e0536a0b1937db8d7352c8e7cae49e9f0ceb)
или [engine 0.8.54 · S26](https://github.com/R3zeProjects/nexus/commit/6a25f2a6809f20261a377686a2b72dad4fc3807b) для одного исполнителя.
Из выбранного исходника строится worker, а ровно шесть файлов принятого Python-клиента
без правок помещаются в приватную часть того же Titan wheel. Lock прежней
схемы связывает SHA исходников с проверяемым worker; отдельная метка в wheel
связывает клиент с тем же engine. Ни чужая ветка, ни второй Python wheel не
устанавливаются. Стандартная сборка без флага продолжает выпускать обычный
T-JOIN, в том числе с engine 0.8.50/0.8.48 для plain text.

```sh
cd "$NEXUS_REPO"
ENGINE=8175e0536a0b1937db8d7352c8e7cae49e9f0ceb
# TITAN — полный SHA именно проверенного кандидата, OUT — новый локальный каталог.
python3 -IB scripts/build_titan_join.py --repo "$NEXUS_REPO" \
  --titan-commit "$TITAN" --engine-commit "$ENGINE" --native-s26 --out "$OUT"
(cd "$OUT" && sha256sum -c SHA256SUMS)
"$VENV/bin/python" -m pip install --no-index --no-deps "$OUT"/wheel/*.whl
```

Получите SHA lock из доверенного отчёта сборки, не из неизвестного каталога.
Готовая модель не скачивается и не поставляется с wheel. Для приёмки
закреплён [официальный Qwen2.5-0.5B-Instruct Q4_0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67),
428 730 208 байт и SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
Другие GGUF не получали такой же приёмки; формат, профиль и допустимый
шаблон всё равно проверяет S26, а не имя файла.

## Команда и API

```sh
"$VENV/bin/nexus" native --model "$MODEL" --max-tokens 1 \
  --joined-lock "$OUT/join-lock.json" --joined-lock-sha256 "$LOCK_SHA256" \
  --joined-model-sha256 "$MODEL_SHA256" --joined-system 'Answer briefly.' \
  --joined-projection-workers 2 --joined-json '2 + 2 ='
```

- `--model` и `--max-tokens` общие с прежней командой. Для S26 допустимо
  1–256 шагов, с учётом вместимости модели. Начните с короткого запроса.
  Без `--joined-json` выводится только законченный непустой текст.
- `--joined-system` явно задаёт системную роль; без него используется
  правило выбранного шаблона, а не обещание совпадения со старым CLI.
  `--joined-window-mib` задаёт рабочее окно чтения весов 1–64 МиБ
  (по умолчанию 1 МиБ, не общий RSS). `--joined-timeout-ms` включает чтение
  SHA модели и запрос (по умолчанию 120 000 мс, без жёсткой гарантии на
  неисправную файловую систему).
- `--joined-projection-workers 2` включает только одновременные проекции gate
  и up на engine 0.8.57. По умолчанию остаётся 1; `1` явно возвращает
  прежнее поведение S26. Общий предел веса в окне не увеличивается. Комплект
  0.8.54 отклоняет `2` до чтения модели; ограничение Linux до одного
  доступного CPU возвращает `projection_affinity`. Fallback на один
  исполнитель отсутствует. Два CPU в affinity не гарантируют два свободных
  ядра; если нужна меньшая загрузка CPU, оставьте 1.
- `--engine` и `--window-mib` относятся только к старому пути. Они
  отклоняются до старта S26, даже если переданный размер равен прежнему
  значению по умолчанию. Неполная группа `--joined-*` тоже ошибка, а не
  разрешение запустить legacy. Значения из `PATH`/ `NEXUS_ENGINE_BIN`
  в S26 не используются.
- SHA локальной GGUF читается перед запросом, затем проверяется, что
  наблюдаемый файл не изменился. Храните модель в доверенном каталоге и
  не заменяйте её параллельно: worker открывает её по пути, не по тому
  же дескриптору Python. Бинарник проверяется принятым S26 через
  исполняемый дескриптор. При отказе нет повторной отправки,
  другого worker или частичного результата.

```python
from nexus_simple.joined_native import JoinedNative

native = JoinedNative(lock=kit_lock, lock_sha256=kit_lock_sha256,
                      model=model, model_sha256=model_sha256, projection_workers=2)
reply = native.generate("2 + 2 =", system="Answer briefly.", max_tokens=1)
assert reply.protocol == "titan-qwen2-chat/1"
print(reply.output, reply.token_ids)
```

API сохраняет `finish_reason` и токены при корректном пустом EOS; CLI, как
старый `nexus native`, не считает пустой текст успешным ответом.

## Явный откат и приёмка

Чтобы отключить только параллельность, уберите новый флаг или установите
1 (`projection_workers=1` в API); тот же проверенный worker остаётся.
Для возврата на legacy удалите все `--joined-*` из **следующей** команды.
Можно явно передать
сохранённый проверенный `--engine /path/to/nexus-engine`. В Python снова
создайте `NativeConfig.for_model(old_worker, model)` и `NexusSession`.
Предыдущий вызов и его локальные данные не переигрываются; нет
автоматической смены настроек, процесса или хранилища.

Из другой директории, в чистом venv с одним установленным S26 Titan wheel:

```sh
taskset -c 4,5 "$VENV/bin/python" -IB "$NEXUS_REPO/scripts/verify_titan_native_chat.py" \
  --repo "$NEXUS_REPO" --titan-commit "$TITAN" --engine-commit "$ENGINE" \
  --lock "$OUT/join-lock.json" --lock-sha256 "$LOCK_SHA256" \
  --previous-worker "$S25_WORKER" --legacy-worker "$V074_WORKER" \
  --projection-workers 2 --real-model "$MODEL"
```

Подставьте два допустимых CPU вашей системы вместо `4,5`. Для проверки
0.8.54 укажите его SHA, привяжите к одному CPU и задайте 1. Без
`--real-model` работают быстрые синтетические ворота. Ворота проверяют
равенство шести файлов закрытого клиента исходнику, контрольные SHA
собранных worker, оба интерфейса, неверные lock/model/worker/S25, EOS и
прежний откат. Для 0.8.57 режим 2 дополнительно гейтируется реальным
отказом при affinity на один CPU. Подтверждённый Release worker 0.8.57
(GCC 14.2, CMake 3.31.10) имеет SHA-256
`9819546b792ad42ad76372da28dfbf69d6ed4686c98aff94e8cc0ea764425756`.

На реальном профиле с одинаковым явным system сравниваются 21 входная
позиция, ID 19, байты `34` и завершение `length` для S26 CLI/API,
принятого S26 и v0.7.4. В старом пользовательском CLI нет флага system:
отдельный вызов для отката проверяет рабочий legacy-путь, а не равенство
ответов с разными настройками.

[Замеры декодера engine 0.8.57](https://github.com/R3zeProjects/nexus/blob/8175e0536a0b1937db8d7352c8e7cae49e9f0ceb/titan_native/docs/S26-gateup.ru.md)
дали −18,14…−23,78% wall time в трёх сопоставимых парах на двух допустимых
CPU, без различий в 607 744 байтах F32 логитов. Медианная цена:
+2,975 с CPU и +540 КиБ пикового RSS. Это не измерение всей команды и не
p95. [Сравнение с v0.7.4](https://github.com/R3zeProjects/nexus/blob/6a25f2a6809f20261a377686a2b72dad4fc3807b/docs/benchmarks/2026-12-15-engine-qwen2-chat.ru.md)
показало исходный компромисс: существенно большая задержка, существенно
меньше RSS. Две проекции сокращают, но не закрывают разрыв. Скрипт сохраняет
один явный замер для каждого CLI/API пути, включая CLI 1 и 2 на том же
wheel, worker и модели; этого недостаточно для смены default.
