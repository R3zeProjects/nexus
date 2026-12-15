# Карта приёмки Titan · контрольная сборка titan-a 0.8.41

**Состояние: не полный релиз.** На 15.12.2026 пройдены отдельные проверки
миграции, совместимости и CLI памяти. Проверка актуальности прямого поля
памяти дала FAIL. Канонического перечня критериев для всех F01–F19 в
проверенных источниках нет. Карта не заменяет [план задач][plan] или
[контракт размещения и физической приёмки][deployment].

## Что именно сравнивалось

| Роль | Точный снимок и граница |
| --- | --- |
| Эталон 0.7.4 | [main и тег v0.7.4 · ca8ba5dc][baseline]. Контрольный wheel SHA-256 `54a628ef7ad72dbad0746bfaf2f9ee059875e6eb733ae522076ae3d93f8e96ce`. |
| Унаследованный продукт | [Titan · f2967ee9][titan], версия Python 0.8.39. От базы логики `6bac2a4f` отличается только `TASK_PLAN.md`. Коммит со статусом приёмки не переносит файлы из других веток. |
| Рабочий wheel 0.8.41 | [Сборка titan-a · d663a4fd][bump]. SHA-256 проверенного wheel `fdee0e2597aeab37fa015ac012eb8afb5ad69b0957f6308fb3981b19a8c1661c`. Только метаданные версии поверх логики Titan; worker, протокол и формат базы не переименованы. |
| Срез карты | [titan-a · 566abf59][a-base]. Здесь уже есть проверка совместимости, миграция, диагностика актуальности и паритет памяти. Они не требуют пересборки или подмены wheel. |

Далее **PASS** означает только указанный сценарий и явно названные сборки.
**FAIL** — наблюдаемый отказ, даже если исходный benchmark засчитал
подстроку. **NOT RUN** — сопоставимого прогона на этой сборке нет.
**В отдельной ветке** и **локальный кандидат** не означают, что изменение
входит в текущий wheel. Слова «принято» в плане относятся к тому снимку,
для которого проведена приёмка, а не ко всему семейству.

### Выпускной контур и политика номера

| Проверка | Что установлено | Как повторить или перепроверить |
| --- | --- | --- |
| Версия и чистая установка | 0.8.41 на Linux: метаданные, CLI и 270 файлов из проверенного wheel. Установка отдельно от исходников; без нового worker. | [Версионный коммит][bump] ([README][version-policy] и [метаданные][package-version]); `nexus --version`; [проверка версий и метаданных][release-check]. |
| Наследование | PASS на закреплённых main/Titan: требуются чистый HEAD, точный diff, совпадение 270 файлов wheel/установки с Git; публичные `chunk_text`, `merge_ids`, простой `NexusMemory`. Среди изменений исполняемых файлов разрешена только строка `__version__`; в метаданных сборки только строка `version`. Дрейф refs сообщается, не принимается автоматически. | [Коммит проверки][inherit-commit], [инструкция][inherit] и [список разрешений этого среза][inherit-control]. Пример в инструкции закреплял более ранний Titan: после ручной сверки для этого среза используйте SHA Titan f2967ee9 из таблицы. |
| Миграция 0.7.4 → 0.8.41 и откат | PASS на синтетике. Обе установки читают первый факт и после нового открытия видят 2 факта (ревизии 1 и 2). Отдельная копия резерва открывается в 0.7.4 и содержит только первый факт; источник и резерв неизменны. Несовпадающая пара, хеш, порча копии и занятое назначение отклонены. | [Коммит gate][migration-commit] и [команда двух установок][migration]. Реальная БД и откат поверх обновлённого каталога не проверялись. |
| Номер перед будущим push | Номер 0.8.41 идентифицирует эту сборку, не релиз и не разрешение на следующее число. Новые номера сверять **непосредственно перед push** по GitHub: исходные версии веток, теги и Releases; номер может быть занят в отдельной ветке раньше тега. При коллизии остановиться, выбрать следующий свободный номер от актуального максимума и заново проверить метаданные, wheel и CLI. | [Правило идентичности снимков][plans-policy], [пример согласованного номера 0.8.41][bump], [пример отдельного кандидата 0.8.40][p4-c]. Для worker фиксировать SHA фактически запущенного файла, а не только метаданные пакета. |

## Семейства: только обнаруженные соответствия

В таблице не вводятся названия неизвестных F-ID. Проценты готовности по всему
F01–F19 из этого списка не выводятся. Отдельные привязки проверены по
[описанию Titan][legacy-features], объектам Git и опубликованным коммитам.

| F-ID | Что присутствует в унаследованном снимке или задокументировано | Что не вошло или не принято здесь |
| --- | --- | --- |
| F03 | Только упоминания зависимости от решений/квитанций в [границах F04][cross-f03]. | Название семейства, полный контракт и его приёмка не установлены. |
| F04 | S01: ограниченный splitter штатно в `chunk_text`. Отдельные API используются явно: идентичность и части документа, холодный архив, горячие окна, намерения, диалог; P1–P3: план, подготовка и [мост в архив][f04bridge]. Есть [код][f04bridge-code] и [проверки моста][f04bridge-tests]; это не замена штатного фасада. | P4 функционально принят на [отдельной ветке 0.8.40][p4-c]; её `nexus_f04/inventory.py` отсутствует в данном Titan/titan-a. Downstream `+2` не переопределён. S08-доставка реальным получателям и S09-отзыв/очистка не подтверждены. Локальный S08-DISPATCH не включён. |
| F05 | S01/S02: явное слияние результатов RRF и [лексический анализ][lexical-code]; штатная политика поиска этим не заменена. В установленном wheel проверен `merge_ids([5,4],[4])`: первым ID 4. | S03 BM25 функционально принят на [отдельной ветке][bm25-doc]; `nexus_f05/bm25.py` отсутствует. Штатный retrieval A/B не проверяет этот opt-in BM25, не закрывает семейство. |
| F06 | [План B06-OPT/B07][titan-plan] связывает задачи с BPCN; в унаследованном коде есть [старый мост BPCN][bpcn-code]. В минимальном A/B обе версии перешли на штатный fallback без PyTorch. | B06-OPT/B07 — отдельные локальные кандидаты, не текущий wheel; B08/B09 ждут совместной приёмки. Аналитическая рекомендация бюджета не подтверждает экономию RAM/VRAM, задержки или качество модели. |
| F08 | [Hybrid CPU worker `nexus-engine-titan`][hybrid-doc], явный выбор и Python-адаптер [`NexusSession`][native-code]. Не штатная замена `nexus-engine`. | Старые [Windows x64 CPU/Vulkan отчёты][old-hybrid] относятся к гибридной линии, не к установленному standalone worker и не к выполнению всего F08. |
| F09 | Явные ISA-профили для hybrid CPU и [опциональный статический C API с отдельным KV][capi-doc]. Статический архив не упакован в Python wheel. | Есть историческая проверка MSVC/SSE4.2/AVX2 на [гибридном стенде][old-hybrid]; на текущем кандидате чистый Windows запуск и перенос по CPU-профилям NOT RUN. |
| F12 | В [плане][titan-plan] есть I04 «локальная замена детали» и SEED. Этот снимок по-прежнему содержит прежние Image/continuity, не новую detail-команду. | I04, CLI detail и SEED проверялись в отдельном локальном кандидате (`f3a7396`, `8a80c83`, `fe14545`), в текущий wheel не вошли. Обученный нейронный путь не принят по синтетике. |
| F13 | Унаследованный Studio [видеодвижок][video-code] есть. [EXPORT-QA][export-doc] проверял MP4/аудио/длительность на отдельной ветке, её функциональная приёмка отражена в Titan TASK_PLAN. | Изменённый blob видеодвижка с ветки EXPORT-QA не вошёл. Ранний отдельный локальный A/B нашего `bdef89f3` выявил 1 кадр в 0.7.4 против 8 исправленных на 1 с, но это не проверка MP4 в 0.8.41. |
| F15 | Унаследованный Studio [3D-движок][model3d-code] и отдельный срез [LOD/QA][lod-commit] с [целевыми тестами][lod-tests]. | Прогон LOD/QA относится к `8c3b51dd`, не к текущему wheel; изменённый blob и тест не унаследованы. Полный neural/Windows 3D сценарий здесь NOT RUN. |
| F01, F02, F07, F10, F11, F14, F16, F17, F18, F19 | В рассмотренных первичных источниках нет подтверждённых названий и критериев этих семейств. | **Неизвестно**, а не «реализовано» или «отсутствует». F16 как тип данных и `T-FINAL-19` как задача общей приёмки не идентифицируют семейства. |

Проверка разницы со статусом: `git diff --name-only 6bac2a4f f2967ee9`
возвращает только `TASK_PLAN.md`. Для чужих веток проверяется не только
родословная, но и содержимое: `git ls-tree <полный SHA> -- <путь>`
показывает наличие или идентичность blob. Сравнить кандидаты
[e7e639d][p4-c], [ab1d1f8][bm25-c], [2dd76d1][export-c] и [8c3b51dd][lod-commit]
с [Titan][titan] и [срезом карты][a-base].

## Отдельно: пользовательские сценарии из руководства 0.7.4

Это сопоставление §2–§10 [закреплённого руководства][guide], **не** раздача
F-ID. Старые разделы о железе, настройке и ошибках не равны выполненному
прогону. «Та же версия» не означает одинаковые CLI, установленный пакет,
собранный бинарник, параметры модели или физическое железо.

| Сценарий из тега | 0.7.4 ↔ titan-a 0.8.41: фактический результат | Осталось |
| --- | --- | --- |
| [§2][guide-install] Установка и первичный запуск | PASS: минимальные wheel в двух отдельных окружениях на Linux, идентичность установленного кода, знакомая команда `nexus --version`. | Чистые Windows установщики, запуск вне checkout на целевой Windows и дополнительные пакеты не приняты. |
| [§3][guide-isa] Выбор ISA | Код и исторические отчёты о [старом гибриде][old-hybrid]; это не новый Windows или standalone-прогон. | NOT RUN для установленного текущего worker и всех требуемых ISA на фактическом железе. |
| [§4][guide-memory] Память CLI/API | [PASS CLI-паритета][mem]: RU текст и UTF-8-файл, `ask-context`, `stats`, логический `forget` и reopen. У обеих 2 факта/2 вектора → 1/1 после удаления, повтор удаляет 0. [FAIL отдельной свежести][fresh]: в prompt 91 MHz, но прямое поле 73 MHz, рев. 1 у обеих. | Правило обновления структурированного поля нужно согласовать. RU-вопросы в паритете вернули фрагменты контекста, а не точное прямое значение. Физическое стирание, `compact` и реальная база NOT RUN. |
| [§5][guide-native] Инференс и режимы вызова | Есть исторические [CPU/Vulkan замеры][old-hybrid], включая реальные модели на старом гибридном маршруте. [Standalone `nexus-titan`][standalone] собирается отдельно и не входит в эту поставку. | NOT RUN на двух сопоставимых установленных worker с одинаковыми весами и настройками. Локальная совместимость S25 одного отдельного кандидата не закрывает T-JOIN и не входит в 0.8.41. |
| [§6][guide-rewrite] Переписывание текста | NOT RUN на паре точных установок. | Сравнить по одному корпусу и одной модели, отдельно корректность и время. |
| [§7][guide-image] Генерация фото | NOT RUN на текущих wheel с обученной моделью и требуемым GPU. | Совместимые веса, физический GPU, качество изображения и пики памяти. |
| [§8][guide-edit] Масочное редактирование | NOT RUN на сопоставимой паре с нейронным `nexus edit`. Локальный I04/detail — другая работа, не штатный нейронный путь. | Проверить геометрию, изменения внутри маски и сохранение вне неё на принятых моделях. |
| [§9][guide-media] Studio, видео/звук/озвучка/3D | Отдельный локальный launcher проверен с обоими wheel: без extras новая справка работает, прежняя `nexus studio --help` отказала на NumPy; с extras `/`, health, system и models ответили HTTP 200 на loopback. Launcher не часть этих wheel и не опубликован в срезе. | NOT RUN: полный сквозной медиапрогон. Отдельные F13/F15 не переносятся отметкой; живые модели, Windows голос и полноценный UI не проверялись. |
| [§10][guide-code] Работа с кодовым проектом | NOT RUN. Локальный старт Studio не доказывает генерацию или восстановление проекта. | Отдельная безопасная синтетическая задача, управляемое исполнение и проверка результата. |

### Сопоставимые метрики, не заявления о лидерстве

| Нагрузка / метрика | 0.7.4 | 0.8.41 | Как читать |
| --- | ---: | ---: | --- |
| Штатный `hash_offline` retrieval: ожидаемый фрагмент | 800/800 | 800/800 | 20 фактов и 10 уникальных вопросов, не 800 разных сюжетов; проверка подстроки не измеряет качество LLM. |
| Тот же retrieval: p50 / p95 | 1,0040 / 2,834 мс | 1,1115 / 3,455 мс | 8 процессов на версию, ABBA×4, один Xeon 8370C vCPU, общий фон. 0.8.41 медленнее в агрегате этой серии; устойчивая разница не установлена. |
| Актуальное прямое поле первого вопроса | FAIL · 73 MHz | FAIL · 73 MHz | 91 MHz в тексте есть у обеих, остаётся старая ревизия 1. В отдельной сверке все 10 полных контекстов совпали по SHA-256. |
| Исполняемый нативный worker: TTFT, prefill/decode, RAM/VRAM/I/O, качество LLM | NOT RUN | NOT RUN | Исторические результаты другого worker не подставлять в эти колонки. |

Исходный [benchmark][runner] не менялся. Точные файлы сравнений
в отдельном локальном архиве `nexus-titan-a-retrieval-074-0841.zip`
(SHA-256 `a19a3c4286d78725647a2a29c2a739b760eb91a309973ae482acfd2d7bfe40f6`);
диагностика прямого поля воспроизводится [опубликованной командой][fresh].
Проверка гипотезы о скорости требует одинаковых моделей, наборов входов,
числа токенов, настройки и фактического маршрута, изолированного времени
и количества повторов. N/A — только если сопоставимого интерфейса нет.

## Что блокирует T-FINAL-19

1. Получить из канонического источника список F01–F19 с критериями и
   историческими обязательствами. До этого неизвестные строки не закрывать.
2. По отдельному контракту решить расхождение `prompt_context` и
   `retrieved_value`, повторить строгий gate: сохранить отказ эталона и отдельно подтвердить исправление на кандидате.
3. Подтвердить точные принятые функции на выбранных коммитах после решения
   об их интеграции, полную установку/откат и сквозные CLI/API/Studio на
   Windows и физическом железе; отдельно выполнить сопоставимый benchmark
   с 0.7.4 и предыдущим принятым маршрутом. Требования к отказам, метрикам и
   профилям — в [контракте][deployment]; отдельный старый отчёт его не заменяет.

[a-base]: https://github.com/R3zeProjects/nexus/commit/566abf59c346027d584b1c3189924a73f2475e0b
[baseline]: https://github.com/R3zeProjects/nexus/commit/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b
[titan]: https://github.com/R3zeProjects/nexus/commit/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b
[bump]: https://github.com/R3zeProjects/nexus/commit/d663a4fd2c67297e52bcda9b9a3f6f5b93437a3b
[version-policy]: https://github.com/R3zeProjects/nexus/blob/d663a4fd2c67297e52bcda9b9a3f6f5b93437a3b/README.md#L1-L9
[package-version]: https://github.com/R3zeProjects/nexus/blob/d663a4fd2c67297e52bcda9b9a3f6f5b93437a3b/pyproject.toml#L5-L10
[release-check]: https://github.com/R3zeProjects/nexus/blob/566abf59c346027d584b1c3189924a73f2475e0b/scripts/release_check.py
[plan]: https://github.com/R3zeProjects/nexus/blob/566abf59c346027d584b1c3189924a73f2475e0b/TASK_PLAN.md
[plans-policy]: https://github.com/R3zeProjects/nexus/blob/566abf59c346027d584b1c3189924a73f2475e0b/TASK_PLAN.md#L1-L19
[titan-plan]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/TASK_PLAN.md
[deployment]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/titan_native/docs/Deployment-contract.ru.md#L66-L97
[inherit-commit]: https://github.com/R3zeProjects/nexus/commit/ef0ec689ab3f7ef2205ee6c62919cd1d223aa186
[inherit]: https://github.com/R3zeProjects/nexus/blob/ef0ec689ab3f7ef2205ee6c62919cd1d223aa186/docs/TITAN-A-COMPAT.ru.md
[inherit-control]: https://github.com/R3zeProjects/nexus/blob/566abf59c346027d584b1c3189924a73f2475e0b/scripts/verify_titan_compat.py#L19-L39
[migration-commit]: https://github.com/R3zeProjects/nexus/commit/d603cb31055f44be8a7554ba5b0711c69ef458e7
[migration]: https://github.com/R3zeProjects/nexus/blob/d603cb31055f44be8a7554ba5b0711c69ef458e7/docs/TITAN-MIGRATION-GATE.ru.md
[cross-f03]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/docs/TITAN-F04-BRIDGE.ru.md#L116-L127
[legacy-features]: https://github.com/R3zeProjects/nexus/blob/566abf59c346027d584b1c3189924a73f2475e0b/README.md#L234-L296
[f04bridge]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/docs/TITAN-F04-BRIDGE.ru.md
[f04bridge-code]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_f04/bridge.py
[f04bridge-tests]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/tests/test_f04_bridge.py
[p4-c]: https://github.com/R3zeProjects/nexus/commit/e7e639d14dcabaed1ce5a4ee193fbe7f4fa208f9
[lexical-code]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_f05/lexical.py
[bm25-doc]: https://github.com/R3zeProjects/nexus/blob/ab1d1f8a2bb93f6950494fa46d94ce8bf47cc10d/docs/TITAN-F05-BM25.ru.md
[bm25-c]: https://github.com/R3zeProjects/nexus/commit/ab1d1f8a2bb93f6950494fa46d94ce8bf47cc10d
[bpcn-code]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_simple/bpcn/bridge.py
[hybrid-doc]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_llama/nexus/core/titan/README.md
[native-code]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_simple/native_engine.py
[old-hybrid]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/docs/benchmarks/windows-x64.md
[capi-doc]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_llama/nexus/titan/README.md
[video-code]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_studio/engines/video_engine.py
[export-c]: https://github.com/R3zeProjects/nexus/commit/2dd76d1955493f9d1068e8103fc77c3745310056
[export-doc]: https://github.com/R3zeProjects/nexus/blob/2dd76d1955493f9d1068e8103fc77c3745310056/docs/TITAN-F13-EXPORT.ru.md
[model3d-code]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/nexus_studio/engines/model3d_engine.py
[lod-commit]: https://github.com/R3zeProjects/nexus/commit/8c3b51dd239e2909f5af8269dc36cccbe0aed5e4
[lod-tests]: https://github.com/R3zeProjects/nexus/blob/8c3b51dd239e2909f5af8269dc36cccbe0aed5e4/tests_studio/test_model3d_lod_qa.py
[standalone]: https://github.com/R3zeProjects/nexus/blob/f2967ee9c9d976e66fd5408c5b5857a4b3dcfe8b/titan_native/README.md
[mem]: https://github.com/R3zeProjects/nexus/blob/fd663d38fd8451530e3e0415a21d536c6f60b22a/docs/TITAN-A-MEMORY-PARITY.ru.md
[fresh]: https://github.com/R3zeProjects/nexus/blob/c71a395abec03c4cb09100a26f5c937e1d81109d/docs/TITAN-A-RETRIEVAL-FRESHNESS.ru.md
[runner]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/benchmarks/repro/run.py
[guide]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md
[guide-install]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L43-L90
[guide-isa]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L91-L120
[guide-memory]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L121-L158
[guide-native]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L159-L211
[guide-rewrite]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L212-L231
[guide-image]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L232-L263
[guide-edit]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L264-L288
[guide-media]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L289-L325
[guide-code]: https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/docs/USAGE-GUIDE-RU.md#L326-L339
