# Titan F04 S08 / S09 · Многоадресная доставка и сквозной логический отзыв

Opt-in расширение поверх локального журнала `nexus_f04/delivery.py` и `nexus_f04/sqlite_recipient.py`. Штатный фасад и поведение по умолчанию не изменяются.

- **`DeliveryJournal.dispatch_all(targets, ...)` (S08):** доставляет ожидающие задачи всем получателям из списка журнала, фиксирует независимые квитанции в SQLite, прерывается при позднем отзыве прав (`PermissionError`) или сбое получателя с сохранением уже подтверждённых квитанций и идемпотентным возобновлением.
- **`SQLiteRecipient.revoke(delivery_id, revocation_id=...)` и `RevocationJournal` (S09):** логически удаляет доставленную строку у каждого подтверждённого получателя, блокирует повторную запись того же `delivery_id`, поддерживает возобновление при частичном сбое и всегда выставляет `physical_erasure_proven=False` (логическое удаление строки SQLite не доказывает физического стирания блоков диска, WAL или внешних бэкапов).

Проверка: `python -m pytest -q tests/test_titan_f04_s08_s09.py tests/test_titan_f04_delivery_053.py tests/test_titan_f04_local_recipient_053.py tests/test_titan_f04_sqlite_recipient_053.py`.
