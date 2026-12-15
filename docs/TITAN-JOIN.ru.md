# T-JOIN: явные Titan wheel и нативный engine

**Только по явному вызову, Linux x86-64 CPU.** Один Python wheel Titan и отдельный
установленный CMake worker из `engine`. Это объединение артефактов, а не слияние
веток. Протокол `titan-session/2`: отдельный локальный GGUF, plain text, `direct` /
`staged`. Команды `nexus native`, `nexus chat`, `nexus ask` и их настройки не изменены.
S25/Qwen2CPU, Studio, GPU и запуск по умолчанию не входят в этот срез.

## Собрать два комплекта

Нужны Git, tar, CMake 3.21+, GCC 13+, Python 3.10+ с pip и setuptools (доступные
локально). Оба исходных коммита должны быть в одном Git-хранилище; рабочее дерево
не используется для сборки. `TITAN` должен указывать на полный SHA проверенного
коммита с этим API. Для исходной проверки engine закреплён на официальных
[0.8.50](https://github.com/R3zeProjects/nexus/commit/d5f562d9600423f9e0ccf47fa6cca55ef0367c28)
и [0.8.48 для возврата](https://github.com/R3zeProjects/nexus/commit/b51da9318e2c94df82f02a5fb5a14d1b58d05d98).

```sh
NEXUS_REPO=/absolute/path/to/nexus
TITAN='ПОЛНЫЙ_SHA_КАНДИДАТА_TITAN'
ENGINE=d5f562d9600423f9e0ccf47fa6cca55ef0367c28
PREVIOUS=b51da9318e2c94df82f02a5fb5a14d1b58d05d98
cd "$NEXUS_REPO"
python3 -IB scripts/build_titan_join.py --repo "$NEXUS_REPO" \
  --titan-commit "$TITAN" --engine-commit "$ENGINE" --out /tmp/kit-current
python3 -IB scripts/build_titan_join.py --repo "$NEXUS_REPO" \
  --titan-commit "$TITAN" --engine-commit "$PREVIOUS" --out /tmp/kit-previous
(cd /tmp/kit-current && sha256sum -c SHA256SUMS)
(cd /tmp/kit-previous && sha256sum -c SHA256SUMS)
```

Установите **один** wheel из `kit-current/wheel/` в чистое окружение через
`pip install --no-index --no-deps <wheel>`. Оба комплекта с одинаковым
`TITAN`, Python и инструментами сборки дают один stamped wheel. Обычный wheel
из pip не выдаёт себя за этот артефакт даже при той же версии: в нём нет
установленного идентификатора исходника. Сборщик сохраняет SHA-256 lock,
wheel и worker, ставит lock последним и не перезаписывает существующий комплект.

**Доверие.** Хеш lock берите из доверенного отчёта сборки или сверенного списка
артефактов, а не пересчитывайте как доказательство подлинности неизвестного
файла. Lock связывает SHA исходников с конкретным бинарником. Python сверяет
идентификатор из установленного wheel, а существующий транспорт проверяет
SHA-256 открытого исполняемого файла до запуска и соответствие запущенного
процесса этому файлу. SHA исходника engine сообщает сборщик; ELF сам по себе
не доказывает происхождение из Git. Это не подпись издателя. Хеш при других
компиляторе или инструментах может отличаться. Модель не входит в комплект.

## Запустить и откатить

```sh
nexus joined --lock /tmp/kit-current/join-lock.json \
  --lock-sha256 "$CURRENT_LOCK_SHA256" --model /models/local.gguf \
  --profile direct --max-tokens 8 --json "Once"
```

Без `--json` выводится только законченный текст. В JSON есть профиль, протокол,
полные SHA, путь и проверенный SHA-256 worker, ID токенов и причина остановки.
Срок генерации, старта и запас транспорта настраиваются отдельно:
`--timeout-ms`, `--startup-timeout-ms`, `--transport-timeout-ms`.
При ошибке статус ненулевой, результата в stdout нет. Не подбирается другой
binary из `PATH`/настроек, не скачиваются файлы и не повторяется запрос.

```python
from nexus_simple.joined_engine import JoinedEngine

engine = JoinedEngine(lock="/tmp/kit-current/join-lock.json",
                      lock_sha256=current_lock_sha256)
with engine.open(model="/models/local.gguf", profile="direct") as session:
    result = session.generate("Once", max_tokens=8, timeout_ms=10000)
    print(result.output)
```

Для возврата закройте сеанс и передайте **путь и доверенный хеш предыдущего
lock** в той же команде/API. Wheel не переустанавливается, файлы и текущая
конфигурация не заменяются. Возврат означает новый явный сеанс, не перенос
его состояния или пользовательских данных.

## Проверка установленного пути

Из другой директории запустите Python из чистого окружения с установленным
stamped wheel. Предыдущий `nexus-engine` из v0.7.4 нужен здесь как заведомо
несовместимый образ (с сохранённым SHA-256), а не как рабочий вариант отката:

```sh
"$VENV/bin/python" -IB "$NEXUS_REPO/scripts/verify_titan_join.py" \
  --titan-commit "$TITAN" \
  --candidate-lock /tmp/kit-current/join-lock.json \
  --candidate-lock-sha256 "$CURRENT_LOCK_SHA256" --candidate-engine-commit "$ENGINE" \
  --previous-lock /tmp/kit-previous/join-lock.json \
  --previous-lock-sha256 "$PREVIOUS_LOCK_SHA256" --previous-engine-commit "$PREVIOUS" \
  --legacy-worker "$LEGACY_WORKER" --legacy-worker-sha256 "$LEGACY_WORKER_SHA256"
```

Ворота: оба профиля, одинаковые байты и ID на закреплённой синтетической GGUF,
сверка `/proc/PID/exe`, отсутствие оставшегося процесса, два перехода на той же
установке. Негативы: чужой SHA lock, другой исходник Titan, замена корректного
бинарника другим, старый протокол при правильном хеше файла. Наличие
предыдущего worker в PATH не превращает ни один отказ в успех.
v0.7.4 несовместима с этим протоколом; сравнение производительности самого
нового opt-in интерфейса со старым CLI было бы сравнением разных контрактов.
