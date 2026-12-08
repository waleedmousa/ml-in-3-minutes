# ML in 3 Minutes · code

Runnable code for every episode of **ML in 3 Minutes** on Runtime Explained. Each folder has the snippet shown at the end of the episode (`try_it.py`) and the output we got when we ran it (`try_it_output.txt`).

- **EP01** · Transformers Explained: Tokens & Embeddings
- **EP02** · Self-Attention Explained: Query, Key & Value
- **EP03** · Positional Encoding Explained: Why Word Order Matters
- **EP04** · Transformer Blocks Explained: Multi-Head Attention
- **EP05** · Next-Token Prediction Explained: How LLMs Write
- **EP06** · Loss Functions Explained: How Wrong Is the Model?
- **EP07** · Gradient Descent Explained: How Neural Networks Learn
- **EP08** · Backpropagation Explained: The Chain Rule in Action
- **EP09** · Overfitting Explained: Train vs Validation vs Test
- **EP10** · Fine-Tuning Explained: Train GPT-2 on Your Own Data
- **EP11** · Quantization Explained: How to Shrink an LLM
- **EP12** · LLM Inference Explained: Why Chatbots Type One Word at a Time
- **EP19** · Linear vs Logistic Regression
- **EP20** · Train, Validation and Test
- **EP21** · Precision vs Recall
- **EP22** · Imbalanced Data
- **EP23** · Bias, Variance and Regularization

## The GPT-2 model file
EP02–EP06 and EP10–EP12 use the real GPT-2 small model from the ONNX Model Zoo (about 665 MB): https://github.com/onnx/models/tree/main/validated/text/machine_comprehension/gpt-2 — download `gpt2-lm-head-10.onnx` and put it next to the script you run.

## EP10 · fine-tuning
`EP10/try_it.py` needs `gpt2_torch.py` and `support_chats.txt` in the same folder (both included), plus the ONNX file above. `pip install torch tiktoken onnx`. About 4 minutes on 2 CPU cores.
`ep10_finetune.py` is the full experiment from the video: 40 training chats, 8 validation chats (used to pick the stopping pass), 6 test chats (scored once at the end).

## EP11 · quantization and EP12 · inference
`try_it.py` in both folders needs only `pip install torch` and runs in seconds.
The full experiments use the support bot from EP10. Build it once with `make_agent.py` (writes `agent_ep10.pt`, about 4 minutes on 2 CPU cores; needs the ONNX file above, `gpt2_torch.py` and the three `support_*.txt` files). Then:
- `EP11/ep11_agent_quant.py` – 16, 8, 4, 3 and 2 bits, one scale vs groups of 32, tested on 14 chats the bot never trained on.
- `EP11/ep11_agent_stats.py` – the outlier numbers: biggest weight vs typical, and how many weights round to zero at 4 bits.
- `EP11/ep11_packed.py` – saves the bot as real packed 8-bit, 4-bit and 2-bit files, measures each file, loads the bot back from it and re-tests.
- `EP12/ep12_inference.py` – prefill vs decode, KV cache, batching and 8-bit weights. Timings change from run to run; `ep12_run1-3.txt` are our three runs, and the video uses the median.

## EP19–EP23 · the interview five
In these five episodes `try_it.py` is the experiment behind every number on screen, and `try_it_output.txt` is what it printed. All five need only `pip install scikit-learn numpy`, use made-up data with fixed seeds, and run in seconds. Our run used Python 3.12, scikit-learn 1.9.1 and numpy 2.5.5; other versions can shift a number slightly.
- `EP19/try_it.py` – 200 days of humidity and rain: a straight line predicts −21% and 117%, the S-curve stays between 0% and 100%.
- `EP20/try_it.py` – a memoriser scores 100% on studied questions and 74% on new ones; the best of 500 coin-flippers scores 64% on the test and 47% on a fresh one.
- `EP21/try_it.py` – 1,000 people, 50 are trouble: one model at three thresholds (0.90, 0.50, 0.02) and the precision and recall of each.
- `EP22/try_it.py` – 10,000 payments, 100 are fraud: always saying "fine" is 99.00% accurate and catches 0; class weights catch 88 at 89.27% accuracy.
- `EP23/try_it.py` – 20 noisy points: a line, a gentle curve, a degree-15 wiggle, and the same wiggle with a ridge penalty, each scored on its own 20 points and on 500 new ones.

Big tech ideas. Broken down. Put to work.
