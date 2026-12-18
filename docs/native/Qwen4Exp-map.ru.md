# E-QWEN4-MAP · что требуется автономному движку для Qwen4Exp

**2026-12-15 · engine `ffd5cf3d3d42a74395819f567718cff0e8ca53c5`.**
Проверен заголовок одного GGUF и реакция каталога S24. Исполнение модели,
точность, скорость, RSS, VRAM и физический I/O **NOT RUN**. Ни байта
весов не загружено. Срез не меняет S25 и не даёт разрешения на E-QWEN4-RUN.

## Откуда взяты данные

1. **G** — [конкретный GGUF Q5_K_M](https://huggingface.co/Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF/blob/f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c/Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf).
   Ответ HTTP 206: `bytes 0-11007327/40877348704`. SHA-256 первых
   11 007 328 байт `4e6bb9e80917f69b7fe903f6e897a35749cf70c8b1385897e37d826e326db672`
   совпал с [закреплённым префиксом](../../nexus_llama/nexus/core/check-qwen4-text.py).
   Это **не** SHA полного файла. В GGUF v3 73 поля и 912 дескрипторов.
   Каталог тензоров начинается на 10 948 801 и заканчивается перед
   11 007 308; далее 20 байт выравнивания. Параметры ниже без префикса
   относятся к `qwen4exp.*`, оси — в порядке GGUF, номер блока с нуля.
2. **Q** — исходная Qwen4-35B-A3B, не квантованный файл G:
   [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)
   и [generation_config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/generation_config.json).
   Сверены только открытые метаданные. Отличия не исправляются заменой полей.
3. **L** — [реализация Qwen4Exp](../../nexus_llama/src/models/qwen4exp.cpp)
   и [словарь](../../nexus_llama/src/llama-vocab.cpp) в дереве старого backend.
   Это источник требований к вычислению, не доказательство их выполнения
   в `titan_native` и не независимый численный эталон.
4. Формат: [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
   [коды типов](../../nexus_llama/ggml/include/ggml.h),
   [геометрия блоков S1](../src/catalog_layout.cpp).

## Словарь, шаблон и границы последовательности

| Источник и наблюдение | Состояние engine и необходимая проверка |
|---|---|
| G: `general.architecture=qwen4exp`, `tokenizer.ggml.model=gpt2`, `pre=qwen4`. 248 320 записей: 248 044 обычные, 33 управляющие, 243 неиспользуемые; 247 587 пар слияния. `add_bos_token`, `add_eos_token`, `clean_spaces` ложны. [Типы](../../nexus_llama/include/llama.h). | [Каталог](../src/catalog.cpp) и [маршрут](../src/routing.cpp) знают семейство qwen4. [S22](../src/qwen2_index.cpp) требует qwen2/qwen2. L выбирает разбиение Qwen35 и при `ignore_merges` сначала проверяет прямое совпадение целого фрагмента. Нужен отдельный профиль со сверкой ID и обратных байтов, не псевдоним qwen2. |
| G: `<\|endoftext\|>` 248044 = padding и `ple.eos_token_id`; `<\|im_start\|>` 248045; `<\|im_end\|>` 248046 = `tokenizer.ggml.eos_token_id`. Q: `text_config.eos_token_id=248044`, но список остановки в generation_config — [248046, 248044]. | Разделить правило остановки вывода и сброс предыстории PLE. Для паритета зафиксировать политику каждого эталона; подстановка первого EOS вместо другого неверна. Проверить оба ID, конец по длине и пустой вывод при первом EOS. |
| G: `<think>` 248068, `</think>` 248069; image/video pad 248056/248057. `tokenizer.chat_template`: 11 670 байт, SHA-256 `fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f`. | Есть [идентификация](../include/nexus_next/text.hpp) и [отдельное оформление](../src/text.cpp) одного хода, не автономный словарь. Сверить ID для high (по умолчанию), low, xhigh, off, с system и без, с буквальными маркерами в теле. Наличие ID не означает поддержку изображений, видео или инструментов. |

## Численный граф и состояние

- **G, Q, L: слои.** `block_count=41`, `nextn_predict_layers=1` —
  40 основных блоков и отдельная MTP-голова `blk.40.nextn.*`, а не 41
  одинаковый последовательный слой. Ширина 2048; заявленный контекст
  1 048 576 — не проверенный предел запуска. В основном графе 30
  рекуррентных блоков и 10 блоков полного внимания (3, 7, …, 39).
  В G есть массивы `attention.recurrent_layers` и `attention.compress_ratios`.
  [Схема S23](../src/dense_schema.cpp) допускает только плотный Qwen2,
  [другая схема](../src/decoder_schema.cpp) — llama. Нужна отдельная
  привязка ролей, в том числе независимое решение о поддержке MTP.
- **G, L: внимание.** Полное: 16 голов Q, 2 KV, ширина ключа/значения
  256, RoPE 64, секции [11,11,10,0], база 10 000 000. Индексатор
  `attention.indexer.*`: 4 головы, ключ 128, top-k 2048, сжатие 4.
  Рекуррентное: `ssm.*` kernel 4, state 128, groups 16, rank 32,
  inner 4096. `hyper_connection.*`: 4 потока, low_rank 256,
  выход через `output_hc_*`. [Плотный путь](../src/qcpu.cpp) не реализует
  это сочетание. Сверять полный и пошаговый проходы на границах блоков,
  индексатор, состояние свёрток и отмену; размер обычного KV недостаточен
  для оценки памяти.
- **G, Q, L: MoE.** 256 маршрутизируемых экспертов, выбираются 8;
  ширина FFN эксперта и общей ветви 512. В каждом из 41 блоков
  `ffn_gate_exps` и `ffn_up_exps` имеют оси [2048,512,256],
  `ffn_down_exps` — [512,2048,256]. L использует softmax-маршрутизацию,
  нормирование выбранных весов, SiLU и отдельный sigmoid общей ветви.
  В [manifest](../src/manifest.cpp) и [execution](../src/execution.cpp)
  есть проверки геометрии и размещения, но [matvec](../src/numeric.cpp)
  требует ранг 2. Проверить границы плоскости эксперта, порядок top-k
  при равных оценках, нормализацию и общий вклад на независимом эталоне.
  Размер всех `*_exps.weight` по каталогу 23 311 941 632 байта, не
  объём чтения за шаг.

### PLE: размер и адресация

**G:** `ple.layers=[1]` и реальные имена `blk.1.ple_*`; в **Q**
`ple_layer_ids=[2]`. Для G привязку задают его ключи и имена тензоров,
а не перенос индексов из другого формата. `ple.ngram_size=3`,
`ple.heads_per_ngram=8`, `ple.conv_kernel=4`,
`embedding_length_per_layer_input=128`. Две группы по восемь голов
дают 16 строк на токен, 2048 значений до дальнейших проекций.
Единственная таблица `per_layer_token_embd.weight` имеет оси
[128,160003584] и тип Q5_1. На строку 96 байт; 15 360 344 064 байта
на таблицу. Наибольшая исключающая граница из `head_offsets` +
`head_vocab_sizes` равна 160 003 086, остаток 498 строк не адресуется.

**L, построение PLE:** контекст — текущий токен, предыдущий, предпредыдущий.
Недостающие предшественники и всё до предыдущего PLE-EOS включительно
замещаются 248044. Текущий EOS сам свою историю не отсекает. Для n=2 и 3
взять XOR произведений токенов на соответствующие `ple.layer_multipliers`
в uint64, затем для каждой головы остаток по её размеру плюс её смещение.
Для первого ID 248045 и пустой истории контрольные адреса первой/последней
голов: 9 099 422 и 155 630 898. Это расчёт по метаданным, не чтение строк.

**Engine:** [read_row](../src/numeric.cpp) проверяет обе оси против
[предела 1 048 576](../include/titan/numeric.hpp). Наличие декодера Q5_1
не снимает ограничения второй оси PLE. Нужен ограниченный выбор строк
без материализации таблицы и без глобального повышения лимита. Проверить
переполнение, длину массивов, границы голов, начало последовательности,
оба значения EOS и совпадение разбиений на пакеты. Состояние свёртки PLE
хранить отдельно от хеша.

## Файл, шарды и форматы

В G нет `split.no`, `split.count` и `split.tensors.count`. Диапазоны
дескрипторов с выравниванием 32 байта не пересекаются и покрывают
40 866 341 376 байт. С заголовком это 40 877 348 704 байта, что совпадает
с полной длиной из Content-Range. Вывод ограничен **одним файлом G**.
[Проверка single](../src/catalog.cpp) отвергает несколько частей с
`selection_requires_single_gguf`. Иной набор шардов — UNKNOWN: нужны
заголовки, длины и SHA каждого файла, общая нумерация, количество и
уникальность тензоров, проверка локальных смещений. Разбиение по
устройствам и файловые шарды — разные свойства.

| Код и тип G | Тензоров | Байт по дескрипторам |
|---|---:|---:|
| 0 F32 | 336 | 93 330 944 |
| 7 Q5_1 | 1 | 15 360 344 064 |
| 8 Q8_0 | 2 | 4 456 448 |
| 12 Q4_K | 17 | 481 923 072 |
| 13 Q5_K | 453 | 19 729 932 288 |
| 14 Q6_K | 81 | 5 167 518 720 |
| 30 BF16 | 22 | 28 835 840 |

Для строки размер равен числу блоков по первой оси × размер блока.
Типы известны [таблице S1](../src/catalog_layout.cpp), [арифметике](../src/numeric.cpp)
и [декодерам](../src/packed_layout.hpp), но это не совместимость ролей.
Например, `token_embd.weight` — Q5_K, а `output.weight` — Q6_K
(417 177 600 байт) при одинаковых осях [2048,248320].
`general.file_type=17` и суффикс Q5_K_M не заменяют проверку по тензорам.

## Повторить без весов

Нужны только локальный префикс G и статические библиотеки чистой Release-сборки
S24 из [README](../README.md). Здесь использован worker из `e7e5416072ccd9689db75d8739e72ff46bb75a30`
(до указанной выше базы менялся только TASK_PLAN.md), SHA-256
`5763235d0f5fea9a45d648c57bcf169befe29b917f08a9b5cfbf85db543b53cb`.
Передайте **ровно** 11 007 328 байт как `$PREFIX`. В обычном CLI
`"$BIN" --inspect-gguf "$PREFIX"` правильный результат — код 6,
`truncated_gguf_weights`, offset 11007308. Усечённый файл не является моделью.

Для проверки метаданных сохраните ниже как `probe.cpp`. Адаптер SourceV1
сообщает длину из Content-Range и запрещает чтение за границей префикса.
Он не создаёт виртуальные веса, не вызывает вычисления и не заменяет
проверку реального файла. Запуск из корня репозитория, `BUILD` — каталог
сборки, `WORK` — временный каталог вне дерева исходников:

```sh
test "$(wc -c < "$PREFIX")" -eq 11007328 || exit 1
echo "4e6bb9e80917f69b7fe903f6e897a35749cf70c8b1385897e37d826e326db672  $PREFIX" | sha256sum -c - || exit 1
g++ -std=c++23 -O2 -Ititan_native/include "$WORK/probe.cpp" \
    -Wl,--start-group "$BUILD"/lib*.a -Wl,--end-group -o "$WORK/probe" || exit 1
"$WORK/probe" < "$PREFIX"
```

```cpp
#include "titan/catalog.hpp"
#include "titan/dense.hpp"
#include "titan/qwen2.hpp"
#include <algorithm>
#include <cstdio>
#include <map>
#include <iostream>
namespace cc=titan::catalog::v1;
namespace q=titan::qwen2::v1;
namespace d=titan::dense::v1;
struct Header final: cc::SourceV1 {
    std::vector<std::byte> bytes = std::vector<std::byte>(11007328);
    cc::Count end=0;
    cc::Count extent() const noexcept override {return 40877348704ULL;}
    cc::Error verify() const noexcept override {return cc::Error::ok;}
    cc::Error read(cc::Count start,std::span<std::byte> buf) noexcept override {
        if (start>bytes.size() || buf.size()>bytes.size()-start) return cc::Error::short_read;
        std::copy_n(bytes.data()+start,buf.size(),buf.data());
        end=std::max(end,start+buf.size());
        return cc::Error::ok;
    }
};
int main(){
    Header src;
    if (std::fread(src.bytes.data(),1,src.bytes.size(),stdin)!=src.bytes.size()) return 2;
    auto scan=cc::scan(src);
    if (!scan){ std::cerr<<cc::reason(scan.error().code)<<' '<<scan.error().offset<<"\n";return 3; }
    const auto& c=**scan;
    const auto& p=c.profile();
    std::cout << "read_end " << src.end << " directory_end; data_start " << c.header().data_offset
              << "; fields " << c.header().fields << "; tensors " << c.header().tensors << "\n"
              << "arch " << p.architecture << " family " << p.family << " experts " << p.used << '/' << p.experts
              << " blocks " << p.blocks << " hybrid " << p.hybrid << "\n";
    std::map<unsigned,std::pair<unsigned,cc::Count>> counts;
    cc::Count total=0;
    for(const auto& t:c.entries()){
        auto& [n,bytes]=counts[t.code];
        ++n; bytes+=t.bytes; total+=t.bytes;
    }
    for (const auto& [type,x]:counts)
        std::cout << type << ' ' << x.first << ' ' << x.second << "\n";
    if(total+c.header().data_offset!=src.extent()) return 5;
    auto vocab=q::load(c);
    auto dense=d::bind(c);
    if(vocab||dense) return 4;
    std::cout << "Qwen2 vocabulary: " << q::reason(vocab.error()) << "; dense: " << d::reason(dense.error()) << "\n";
    return (vocab.error()!=q::Error::unsupported_profile || dense.error().code!=d::Error::unsupported_architecture);
}
```

Получено: граница чтения 11 007 308, начало данных 11 007 328,
`qwen4exp` → `qwen4`, hybrid=1, 8/256, 41 блок, типы и объёмы как в таблице.
Загрузка словаря Qwen2 вернула `unsupported_tokenizer`, плотная схема —
`unsupported_architecture`. Это ожидаемые отказы, а не паритет.

**Граница приёмки.** Полная контрольная сумма и численная целостность
тензоров G не проверялись. До прогона нужны согласованные веса, независимый
эталон ID, состояния, маршрутов и логитов, одинаковые корпус и политика
остановки. Сравнение с 0.7.4 и внешней реализацией, prefill/decode, память
и I/O под нагрузкой — NOT RUN. Нельзя переносить сюда результаты Qwen2.5.

### Отдельная сверка с 0.7.4

Тег [v0.7.4](https://github.com/R3zeProjects/nexus/commit/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b)
разрешён в `ca8ba5dcb3c320b23a0d600673d9ead735b5af7b`. В нём нет
`titan_native` и API `catalog::v1::SourceV1`. Процедура чтения заголовка
выше для него неприменима. В старом backend файл
[реализации PLE](https://github.com/R3zeProjects/nexus/blob/ca8ba5dcb3c320b23a0d600673d9ead735b5af7b/nexus_llama/src/models/qwen4exp.cpp#L1442-L1486)
совпадает с L (Git blob `29950e3ae7bd54c6a16f44547bfdf9ba15f8907b`).
Это позволяет отдельно сверять арифметику адресов; запуск всей модели
не вытекает из совпадения исходников. Таблица объёмов — свойство файла G,
а не замер производительности двух реализаций.
