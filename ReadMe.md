# Fine-tuning OLMoE on GSM8K with **GRPO**

This guide shows how I fine-tuned a 7 B Mixture-of-Experts (MoE) model on the GSM8K math dataset using GRPO, all on a single 16 GB GPU.

---

## 1. Model Choice

| Candidate | Params | Fits 16 GB? | Notes |
|-----------|--------|-------------|-------|
| **allenai/OLMoE-1B-7B-0125-Instruct** | 7 B | ✅ | Chosen. Best quality/size trade-off. |
| microsoft/Phi-mini-MoE-Instruct | 7 B | ✅ | Similar size; kept as backup. |
| Qwen/Qwen1.5-MoE-A2.7B | 14 B | ❌ | Too large. |

OLMoE repo → <https://github.com/allenai/OLMoE>

---

## 2. Why GRPO (not PPO)

1. **Fewer Samples Needed** – GRPO re-uses on-policy data, cutting GPU time.
2. **Lower Memory Use** – It needs fewer extra tensors than PPO, so it fits on 8-16 GB cards.

These points make GRPO a better match for GSM8K, where each math problem is long.

---

## 3. Reward Design

Given the time constraints I decided to adpot the reward functions Based on **UnslothAI**’s work (<https://docs.unsloth.ai/basics/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo>).

These functions give smooth feedback. They score the final answer, the output format, and even “close” answers.

1. **Exact Answer (3 pts)** – Full score for the correct number.
2. **Format Bonus (±0-2 pts)** – Rewards `<thinking>` … `</answer>` tags.
3. **Close Answer (≤0.5 pt)** – Smaller reward if the number is within ±10-20 %.

This mix gives steady learning instead of all-or-nothing signals.

---

## 4. Code Layout (main files)

```
main.py            # train entry-point
trainer.py         # GRPO training loop
config.py          # hyper-params
utils.py           # reward helpers, logging
model_manager.py  # load model and use hooks
```

### Expert Utilization Monitor

`model_manager.py` adds hooks that track how often each MoE expert is picked and the routing entropy. During training we can monitor multiple logs including:

- `routing_entropy` – Diversity of expert routing decisions.
- `expert_usage_ratio` – max / min expert load.

This helps spot imbalances or dead experts early.


### Key Libraries

- Transformers, Datasets, TRL
- Weights & Biases for logs

---

## 5. Hardware

- RunPod NVIDIA RTX 2000 Ada, 16 GB VRAM (the closest I found to RTX 4080)
- Training time ≈ **1 h 30 min**

---

## 6. How to Start Training

```bash
pip install -r requirements.txt # install dependenies
```

```bash
python main.py  # uses settings in config.py
```

---

## 7. Results

### Wandb Logs
- Key metrics and logs are available in the [Wandb report](https://api.wandb.ai/links/bouabda-yassin-looksgoodai-technologies/9fvpgd49)
- All metrics can be accessed in the Wandb dashboard during the interview

### Test Model
- I added a notebook for quick test
- I run an eval on 100 sample from GSM8K available in the "evaluation_metrics/" folder
### Model Card
The model is published on HuggingFace: [yassine-boua/olmo-gsm8k-finetuned](https://huggingface.co/yassine-boua/olmo-gsm8k-finetuned)


## 8. Imporvement 
- Run multiple expirements with different configuration (num_generations, learning rate, etc.)
- Train for more steps 
- Imporve the reward functions
- **Test finetuned model and base model on GSM8K** and compare results (sadly  Idind't have time to evaluate on the whole dataset)

