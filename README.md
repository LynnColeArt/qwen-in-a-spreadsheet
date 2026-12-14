# Qwen in a Spreadsheet

A 541 MiB LibreOffice Calc workbook that stores the complete Qwen 3.5 0.8B Q4_0 checkpoint in 31,280 cells. The model weights and tokenizer are packed into Base64 blocks on **Weight Bytes**. **Tensor Index** maps all 320 tensors to their offsets and worksheet rows.

## Try it

1. Download and unzip [the release bundle](https://github.com/LynnColeArt/qwen-in-a-spreadsheet/releases/latest).
2. On Linux, install LibreOffice Calc and Python UNO (packages `libreoffice-calc` and `python3-uno` on Debian and Ubuntu). Install a [Qwen 3.5-compatible build of llama.cpp](https://github.com/ggml-org/llama.cpp/releases) with `llama-server` on your `PATH`.
3. Run `./start-chat.py` from the extracted folder. If your `llama-server` is elsewhere, set `CALC_QWEN_LLAMA_SERVER` to its executable path.
4. Type a message in the yellow **B8** cell and press Enter. Replies appear in column C. Enter `/new` to start a new context and keep the earlier transcript.

The launcher creates `Weights Chat.ods` and saves the transcript after each reply. At startup it decodes the cells into a temporary GGUF file and compares the SHA-256 to the published checkpoint. llama.cpp runs inference on the CPU and listens on loopback. Startup needs about 537 MiB of temporary disk space for the recovered model.

Open **RMSNorm** in `Weights.ods` and edit column B to see a real Qwen normalization operation recalculate with gains from the checkpoint. Its input vector is synthetic. The chat's complete forward pass runs in llama.cpp.

## Checkpoint provenance

The [ggml-org Q4_0 checkpoint](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/blob/1c0b5292de5ccd62235595d1557c0d70d46c3d9d/Qwen3.5-0.8B-Q4_0.gguf) is a quantization of [Qwen 3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), published under [Apache-2.0](LICENSE-Apache-2.0). This project repackages the GGUF bytes in an ODS workbook. To rebuild the workbook from the pinned GGUF, use `python pack-weights.py <checkpoint.gguf> Weights.ods` in a Python 3.11+ environment with the `gguf` package installed.
