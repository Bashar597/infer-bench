# infer-bench

A command-line tool that measures how fast a small language model runs on a GPU, and compares the result with the fastest speed the GPU's memory allows.

**Qwen2.5-0.5B on an NVIDIA T4: 122 tokens/s at batch size 1 (38% of the memory-bandwidth limit) and 1,802 tokens/s in total at batch size 32,** using FP16 and `torch.compile`. Plain Transformers reaches 37 tokens/s (12%) and 1,108 tokens/s.

![Measured decode speed at batch size 1 next to the memory-bandwidth limit](results/charts/roofline.png)

## Results

All runs used one Tesla T4 on free Google Colab. The tables use 128-token prompts and 128 generated tokens. Every setting, including longer prompts, is in [results/results.csv](results/results.csv).

### Qwen2.5-0.5B-Instruct

| Backend | Precision | First token (ms) | Decode at batch 1 (tok/s) | Bandwidth limit (tok/s) | % of limit | Peak memory at batch 1 (MB) | Total at batch 32 (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformers | FP16 | 29.9 | 37.3 | 324 | 12% | 1,003 | 1,108 |
| Transformers | FP32 | 30.5 | 36.3 | 162 | 22% | 1,998 | 931 |
| Transformers | INT8 | 147.0 | 7.7 | 508 | 2% | 651 | 219 |
| Transformers + torch.compile | FP16 | 34.5 | 121.8 | 324 | 38% | 1,008 | 1,802 |

### TinyLlama-1.1B-Chat

| Backend | Precision | First token (ms) | Decode at batch 1 (tok/s) | Bandwidth limit (tok/s) | % of limit | Peak memory at batch 1 (MB) | Total at batch 32 (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformers | FP16 | 28.2 | 39.0 | 155 | 25% | 2,219 | 1,211 |
| Transformers | FP32 | 91.0 | 43.3 | 77 | 56% | 4,427 | 487 |
| Transformers | INT8 | 118.5 | 10.8 | 291 | 4% | 1,261 | 263 |
| Transformers + torch.compile | FP16 | 34.6 | 79.3 | 155 | 51% | 2,227 | 935 |

"Decode" is the speed of one answer after its first token. "Total" adds up all the answers in the batch.

![Total decode throughput against batch size](results/charts/throughput.png)

![Time to first token against prompt length](results/charts/ttft.png)

![Peak GPU memory against batch size](results/charts/memory.png)

## Why there is a limit

A model answers in two phases. In **prefill** it reads the whole prompt at once, which decides the time to first token. In **decode** it writes one token at a time, and for every token the GPU has to read all of the model's weights from memory. That gives a simple upper limit at batch size 1:

```
max tokens/s = memory bandwidth / bytes of weights read per token
```

Qwen2.5-0.5B has 494 million parameters. In FP16 that is 0.988 GB per token. The T4's specified bandwidth is 320 GB/s, so the limit is 320 / 0.988 = 324 tokens/s. TinyLlama reads 2.07 GB per token, so its limit is 155 tokens/s.

The specification is a peak. Reading a large array on this T4 reached 274 GB/s. Against that number, compiled Qwen reaches 44% of the limit and compiled TinyLlama 60%.

Batching helps because the weights are read once per step for the whole batch. Compiled Qwen produces 14.8 times more tokens per second at batch size 32 than at 1, while each answer takes 2.5 s instead of 1.1 s.

## What surprised me

**Plain Transformers was not limited by the GPU's memory.** Its decode speed for one answer stayed near 37 tokens/s for Qwen in FP16 and FP32, and near 39 for TinyLlama, which has twice the weights. At batch size 32 a Qwen step took almost the same time as at batch size 1. Time that doesn't depend on the amount of data points to the cost of launching the work from Python on the CPU. `torch.compile` removes much of that cost, and Qwen became 3.3 times faster.

**`torch.compile` is not always faster.** At batch size 32 it was slower than plain Transformers for TinyLlama (935 against 1,211 tokens/s) and for Qwen with 2,048-token prompts (394 against 679). The compiled version uses a KV cache of fixed size. A likely reason is that attention then does more work per step, but I did not profile it.

**INT8 saved memory and lost speed.** It used 35% less memory for Qwen and 43% less for TinyLlama at batch size 1, but decoding was 3.6 to 4.8 times slower than FP16. INT8 has the highest limit because it reads the fewest bytes, and it got the least out of it: 2% and 4%.

## Does lower precision change the answers?

| Model | Precision | Perplexity | Tokens equal to FP16 | Identical answers | Tokens before first difference |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | FP16 | 22.898 | 100% | 100% | 128 |
| Qwen2.5-0.5B-Instruct | FP32 | 22.898 | 93% | 81% | 119 |
| Qwen2.5-0.5B-Instruct | INT8 | 22.966 | 29% | 0% | 30 |
| TinyLlama-1.1B-Chat-v1.0 | FP16 | 12.834 | 100% | 100% | 128 |
| TinyLlama-1.1B-Chat-v1.0 | FP32 | 12.834 | 89% | 88% | 113 |
| TinyLlama-1.1B-Chat-v1.0 | INT8 | 12.921 | 23% | 6% | 26 |

Perplexity measures how surprised the model is by a real text, and lower is better. INT8 raised it by less than 1%, so the model is about as good at predicting text. Its answers are still different: with greedy decoding, one different token can change everything after it, and the first difference came after about 30 tokens on average. Even FP32 did not always match FP16. Token agreement shows whether the answers are the same, not whether they are worse.

## How it is measured

- **Prompts:** 50 prompts per length, cut to exact token counts from *Pride and Prejudice* ([Project Gutenberg](https://www.gutenberg.org/ebooks/1342)). The book is downloaded when needed and is not stored here.
- **Runs:** 2 warm-ups, then 5 timed repeats with different prompts. Compilation happens during the warm-ups. The tables show medians.
- **Clock:** the GPU is synchronized before the clock starts. Each token's time is taken when it arrives on the CPU, which waits for the GPU to finish it.
- **Decoding:** greedy, always exactly 128 new tokens.
- **Memory:** the peak allocated by PyTorch during the timed repeats.
- **Sweep:** Qwen with batch sizes 1 to 32 and prompts of 128, 512 and 2,048 tokens (72 settings). TinyLlama with batch sizes 1, 4, 16 and 32 and prompts of 128 and 1,024 tokens (32 settings), because its context is 2,048 tokens. No setting ran out of memory.
- **Quality:** 16 questions with 128-token answers, and perplexity on 8,192 tokens of the book.
- **Versions:** PyTorch 2.14.1, Transformers 5.24.1, bitsandbytes 0.51.0, CUDA 13.0. The rest is in [results/env.json](results/env.json).

## Does it reproduce?

I ran the whole Qwen sweep again three days later, on a new Colab T4, with only the public notebook.

| Qwen2.5-0.5B, FP16, 128-token prompts | First run | Repeat |
| --- | ---: | ---: |
| `torch.compile`, batch 1 (tok/s) | 121.8 | 121.6 |
| `torch.compile`, batch 32 total (tok/s) | 1,802 | 1,797 |
| Transformers, batch 1 (tok/s) | 37.3 | 35.0 |
| Transformers, batch 32 total (tok/s) | 1,108 | 1,074 |

Decode speed was within 10% of the first run for all 72 settings, with a median difference of 2.6%. Peak memory and the INT8 quality scores were the same. Time to first token was less stable: 47 of 72 settings were within 10%, and the largest difference was 25%. The repeat is in [results/repeat](results/repeat).

## Limitations

- This is one type of GPU. The tables show one Colab session per model, and only the Qwen sweep was repeated. Colab's CPU affects the plain Transformers numbers.
- With 5 repeats, the 95th percentiles in the CSV are rough.
- Plain Transformers varied between repeats, for example from 30 to 38 tokens/s for Qwen at batch size 1.
- All prompts in a batch have the same length. Real traffic does not.
- INT8 was tested with bitsandbytes only, and not with `torch.compile`.
- Servers built for inference, such as vLLM and TensorRT-LLM, were not tested.

## Run it yourself

On free Colab, open [notebooks/colab_run.ipynb](https://colab.research.google.com/github/Bashar597/infer-bench/blob/main/notebooks/colab_run.ipynb), choose a T4 GPU and run the cells from top to bottom. The Qwen sweep takes about an hour and a half.

On your own NVIDIA GPU, with Python 3.12 or newer:

```bash
git clone https://github.com/Bashar597/infer-bench
cd infer-bench
pip install -e ".[int8]"
infer-bench run --config configs/t4_qwen.yaml --out my-results
infer-bench quality --config configs/t4_qwen.yaml --out my-results
infer-bench plot --out my-results
infer-bench report --out my-results
```

Set `bandwidth_gb_s` in the config to your GPU's memory bandwidth. Results are saved after every setting, so a run that stops continues where it left off. A setting that runs out of memory is recorded and skipped.

The tests run on a CPU with a tiny random model:

```bash
pip install -e ".[dev]"
pytest
```

## Models and license

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) are both released under Apache 2.0. The code in this repository is under the [MIT license](LICENSE).
