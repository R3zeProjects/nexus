# E-S25-Q4-DECODE-B-CONFIRM · подтверждающая серия

`confirm.patch` — материал стенда, не изменение рабочего runtime.
Временная копия имеет **только B**: для Q4_0 матриц блоков при
явном лабораторном ключе `NEXUS_QCPU_Q4_B_CONFIRM=1` применяется
локальный разбор FP16-масштаба. Проверка FE остаётся **перед каждым
блоком**; C и оконной FE нет. Итоговое умножение остаётся
ordered binary64 с прежним порядком, без FMA или fast-math.
Прочие форматы, embedding, LM head и public API не менялись.
Не устанавливать частный бинарник и не отправлять его в release.

## Воспроизведение

Git, CMake, GCC 13+, Python 3.11+, Linux x86-64.
В записи GCC 14.2.0, CMake 4.5.1. Закреплённый GGUF, stock
engine-a 0.8.46, публичный Hero 0.7.4 и отдельный raw Hero 0.7.4 —
из [приёмки](../README.ru.md). Веса не скачиваются и не входят в пакет.

```sh
ROOT=$(git rev-parse --show-toplevel)
B="$ROOT/benchmarks/s25_real_qwen25/q4_decode_b_confirm"
D=$(mktemp -d)
BASE=8d91cfe5ae001eb1a056d6689ddced5e439f6baf
git worktree add --detach "$D/src" "$BASE"
test "$(git -C "$D/src" rev-parse HEAD:titan_native)" =   c9db7cef583efb71dad8863b5171e74d53b33770
git -C "$D/src" apply --check "$B/confirm.patch"
git -C "$D/src" apply "$B/confirm.patch"
cmake -S "$D/src/titan_native" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$D/build" --target nexus-titan nexus-s25-q4-b-unit --parallel 3
TRIAL="$D/build/nexus-titan"
UNIT="$D/build/nexus-s25-q4-b-unit"
TRIAL_SHA=$(sha256sum "$TRIAL" | cut -d' ' -f1)
UNIT_SHA=$(sha256sum "$UNIT" | cut -d' ' -f1)
PLAN_SHA=ac0cbd9fd746b7f1329f3ea3ca660fda631ebab309789ff488209078a5e34e61
python3 -I -B "$B/run.py" --model "$QWEN_GGUF" \
  --worker "$NEXUS_046_WORKER" --trial "$TRIAL" --trial-sha256 "$TRIAL_SHA" \
  --public074 "$HERO_074_WORKER" --raw074 "$HERO_074_REFERENCE" \
  --unit "$UNIT" --unit-sha256 "$UNIT_SHA" --prereg-sha256 "$PLAN_SHA" \
  --out "$D/result.json"
```

Команда `"$UNIT"` проверяет FP16, parity и отказ без весов.
Полный runner сначала проверяет все raw кадры и ошибки. Затем
измеряет три префикса, по восемь пар stock/B, по четыре AB и BA
в заранее фиксированном перемешанном порядке. CPU 4 закреплён в
[preregistration](preregistration.json), SHA сообщён до замеров.
Берётся только первый тихий блок на префикс, но **все** отвергнутые
замеры сохраняются, а не исправляются перестановкой данных.
Первый проваленный A/A допускает одну полную повторную попытку
после паузы; продолжающийся шум означает «не допущено».

Каждый timed worker запускается лёгким новым процессом-наблюдателем
с низким собственным RSS. Запуск Python-наблюдателя и разбор
raw logits не входят в native wall: иначе крупные аллокации
Python до fork/exec могли бы стать нижним пределом worker RSS.
Измеряется worker от запуска до wait4. Hero 0.7.4 измеряется
тем же наблюдателем, но raw reference Hero не заменяет public wall.

## Критерий

На **каждой** нагрузке требуются отдельные медианы wall и CPU
не менее чем на 10% ниже stock, положительная нижняя парная
граница и пик RSS не более 105% stock в каждой принятой паре.
Для каждой пары эффект — `1 − B/stock`. Бутстреп resamples берёт
целые пары с одними индексами для wall и CPU; односторонняя
граница для каждой из шести конечных точек использует 0,05/6.
Также проверяется консервативная непараметрическая нижняя
граница: при восьми независимых стационарных парах минимум
является нижней границей парной медианы с вероятностью
непокрытия не более 1/256. Это не доказательство стационарности;
её нарушение ищет отдельно зарегистрированный A/A guard.
E2E p95 **NOT RUN**, восемь наблюдений не дают надёжного хвоста.

Вердикт ABC не пересматривается. Этот срез не назначает версию,
не меняет default и не выдаёт локальный опыт за поставку.
[Таблицы](../../../docs/benchmarks/2026-12-15-engine-a-s25-q4-decode-b-confirm.ru.md)
· [read-only .52 и Fafnir](official52-review.ru.md)
· [Сырые данные](result-046-cpu.json).
