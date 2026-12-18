# E-QWEN4-HC-ATTN-PRENORM · Преднормализация HC слоя 0

Узкий opt-in узел для `qwen4exp`: выполняет групповую `RMSNorm` (отдельно по каждому из 4 потоков длиной 2048, `eps = 1e-6`) и поэлементное умножение на `blk.0.hc_attn_norm.weight` (`F32 [8192]`, 32 768 байт) в побитово точном порядке Hero `v0.7.4` (`ggml_rms_norm` → `ggml_mul`).

Не выполняет HC-проекции, внимание, KV-кеш, MoE или генерацию (`generation: false`).

## CLI

```sh
nexus-titan --qwen4-hc-attn-prenorm model.gguf --hidden-f32le [--window-bytes N] [--weight-bytes N] [--bits] < hidden.f32le
```

- На `stdin` подаётся ровно `4 × 2048 × 4 = 32 768` байт little-endian F32 в порядке `[stream][feature]`.
- При неверной длине, нефинитных входах/весах, несоответствии метаданных (`qwen4exp`, `width=2048`, `streams=4`, `eps=1e-6`) или превышении `--weight-bytes` возвращается структурированная ошибка (код 6) без частичного вывода.
- Код 2 — неверные аргументы CLI.
