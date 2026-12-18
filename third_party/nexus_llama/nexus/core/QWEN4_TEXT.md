# Qwen4Exp: text inputs

This implements a deliberately narrow single-user-turn, optional-system subset of the
**exact** embedded template in the target [GGUF](https://huggingface.co/Abiray/Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF/tree/f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c).
The model filename is not a switch. Both the Nexus and the comparison driver
use the same input IDs. This is not a change to the original GGUF or the
upstream library. A true value of ready.qwen4_text_v1 confirms that both
the architecture and the recognized template match.

    {"op":"generate","chat":true,"prompt":"Test","reasoning_effort":"off","cache":false,"reuse":false}

The default for the recognized Qwen4Exp template is high, matching the
embedded Jinja and [model documentation](https://huggingface.co/Qwen/Qwen4-35B-A3B).
Options: high, low, xhigh, off. Python: session.generate("Test", chat=True,
reasoning_effort="off"). Standard adapter calls without this option keep the
model default. The Python adapter refuses explicit effort on a worker without
the capability flag. Requesting an effort for another model or a raw prompt
is an error. For other Qwen4Exp template versions, chat mode returns an
explicit unsupported-template error instead of silently substituting ChatML;
use a correctly pre-rendered **trusted** raw prompt with chat:false.
Other architectures' chat paths and raw input are unchanged.

Framing and message bodies are tokenized separately. Message text cannot
insert control IDs even when it contains literal tag-like strings. This
does not add assistant-history, tools, images, video, audio, streaming
reasoning separation or a full template interpreter. With thinking enabled,
generated text may include reasoning and control tokens; don't send it
directly to a structured-output consumer. Compare only equal prompt token
streams with the same effort. Regenerate old Qwen4Exp chat benchmarks;
the earlier ChatML driver omitted the default system header and the
generation prefix. No run on the full Qwen4 weights is implied.

Build test-nexus-qwen4-chat as well as both drivers (enable NEXUS_BUILD_TESTS).
The default CTest requires no model. To verify the exact vocabulary pass the
full model as the sole positional argument to test-nexus-qwen4-chat, or run:

    python -B check-qwen4-text.py --model path/to/model.gguf --binary path/to/test-nexus-qwen4-chat --lib path/to/libllama.so

On Windows use the paths to the .exe and llama.dll. This independent script
needs Jinja2 and can also read a prefix of at least 11,007,328 bytes instead of
the full model. It checks the prefix hash, renders eight plain-text cases,
compares them with the previous C API, then creates a temporary zero-tensor
vocabulary fixture to test native IDs and handling of literal tags. No weights
are read from the payload, generated or distributed. A vocabulary check
does not measure generation, output quality, memory under load or speed.
