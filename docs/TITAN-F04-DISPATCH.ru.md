# F04 S08. Явная локальная доставка одного плана

Это отдельный API для **одного** заранее известного плана P3. Он
не меняет NexusMemory, не проверяет полноту инвентаря P4 и не передаёт
данные по сети. Для владельца `DeliveryEntry(operation_id, link)`
закрепляет независимо сохранённую `ArchiveLink`, а не новый источник
прав. `ArchiveBridge.load` проверяет обе копии; изменения прав или
исходника не разрешают вернуть частичный результат.

```python
from nexus_f04.delivery import DeliveryEntry, DeliveryJournal

entry = DeliveryEntry(operation_id, archive_link)
journal = DeliveryJournal.create(
    "dispatch.sqlite", bridge, entry, ("processor-a", "processor-b"),
    journal_id="my-dispatch-01", retain=True,
    check_archive=approve_p3, check_recipient=approve_recipient,
)
pending = journal.pending(check_archive=approve_p3, check_recipient=approve_recipient)
```

Владелец держит общее разрешение и сериализует выдачу/отзыв. Ревизия
прав монотонна и меняется при каждом отзыве или повторной выдаче;
`authority_revision` только читает её. `approve_p3` рассматривает
обычный запрос `ArchiveBridge.load` с правами `read_prepared` и
`read_archive`; проверка получателей отдельно проходит на фазах
`access` и `release` для всего упорядоченного списка. Разрешение
должно быть точным `True`. После последнего разрешения обе копии
проверяются ещё раз. Данные не читаются из другой неподтверждённой пары.

Для повторного открытия используйте `DeliveryJournal(...)` с прежней
записью, списком и ID журнала, не `create`. Отсутствующую, чужую или
повреждённую базу нельзя молча заменить. Журнал хранит только сведения
о подтверждениях, не payload; `acknowledge` принимает независимо
наблюдаемый исход, одинаковое повторное подтверждение возвращает
`False`. Самостоятельно создавать подтверждение из ожидаемого текста
нельзя. Порядок и точный UTF-8 проверяются, в том числе CRLF, NUL и
комбинируемые символы.

Для полного инвентаря используйте отдельный P4, а не этот маршрут.
Создавайте базы в закрытых локальных каталогах.
