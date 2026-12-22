# GRPO variants lab

Why can getting a question right twice teach a policy more than getting it right four times? Score four attempts at the capital of France, inspect how six methods weight those attempts, then watch a three-city policy learn on a CPU.

The lab computes real derivatives with [PyTorch](https://github.com/pytorch/pytorch). It exports an interactive HTML file and all the underlying numbers. You can switch examples, change the token budget, vary a probability and swap the rarity of two rewards. After installation everything runs offline.

## Run

Use Python 3.11–3.13 and a compatible PyTorch installation. In an activated virtual environment, run

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
python -B lab.py --html artifacts/index.html --json artifacts/results.json
```

Open `artifacts/index.html` in a browser. It contains the data and works from disk. To print just the six summaries, run `python -B lab.py`. The HTML and JSON flags are independent. Existing output files at the requested paths are replaced.

## What to try

| Method | Experiment | What to look for |
| --- | --- | --- |
| [GRPO](https://arxiv.org/abs/2402.03300) | Compare Paris, Lyon, Paris, Rome with four perfect replies. | The mixed group gives advantages of +1, −1, +1 and −1. A uniform group gives four zeros. |
| [Dr. GRPO](https://arxiv.org/abs/2503.20783) | Compare “Try Lyon” with “It could be Lyon”. Count one token per word. | GRPO weights each token by ½ or ¼. With a budget of eight, Dr. GRPO weights each by ⅛. Its unscaled advantage of −0.5 gives a slope of −0.0625 per token before averaging replies. |
| [DAPO](https://arxiv.org/abs/2503.14476) | Draw France, Spain and Italy with four, two and zero successes. Refill with Peru at three successes. | Only Spain and Peru supply comparisons. Eight replies survive out of sixteen. |
| [GSPO](https://arxiv.org/abs/2507.18071) | Set token ratios for “It is Paris” to 0.5, 1 and 2. | The sequence ratio is the geometric mean, 1. All three derivatives survive, while GRPO clips the last token. |
| [CISPO](https://arxiv.org/abs/2506.13585) | Raise the probability of Paris from 0.40 to 0.50 at advantage +1. | The ratio reaches 1.25. GRPO gives a zero slope. CISPO freezes the clipped weight, leaving a slope of 1.2. |
| [GDPO](https://arxiv.org/abs/2601.05242) | Score `Paris`, `["Lyon"]`, `["Rome"]` and `Nice` for the correct city and for a one-string JSON array. Replace the Rome array with plain Paris. | Three replies tie at one point under addition. Normalizing each channel first favors the rarer success. The preference flips after the swap. |

## How the updates work

For each prompt, the basic advantage is the reward minus the group mean, divided by the population standard deviation. A constant channel contributes zero. GDPO normalizes channels independently across replies, sums them with equal weights and standardizes across the batch. Dr. GRPO uses only the centered reward.

Let $r$ denote the current probability of a sampled token divided by the frozen rollout probability, conditional on the same prefix. Let $A$ denote its reply advantage. The usual quantity to maximize per token is

$$
\min\left(rA,\; \operatorname{clip}(r,\ell,u)A\right).
$$

The default interval is $[0.8,1.2]$. A positive advantage stops gaining above the upper cap, and a negative one stops gaining below the lower cap. GSPO replaces the token ratios with one ratio per reply, $\exp(\operatorname{mean}_t \log r_t)$. CISPO instead differentiates a weighted log probability with a detached clipped ratio. Its scalar objective value has different units. Compare the derivatives.

GRPO and GDPO average over valid tokens within replies, then over replies. Dr. GRPO uses a fixed denominator for each reply. DAPO and CISPO average across all valid tokens in the batch. DAPO raises the upper bound to 1.28 and resamples groups with uniform binary outcomes. The experiments use complete short responses and omit truncation penalties and KL regularization.

The derivative plots hold the sampled replies fixed and measure the slope with respect to their selected log probabilities. The training trace propagates those derivatives through shared logits.

## Training trace

Each method starts with equally likely Paris, Lyon and Rome. The policy samples eight groups of four answers for each of twelve rounds, with two gradient-ascent steps per batch and learning rate 0.22. The only reward here is city correctness. A DAPO round stops with an error if 512 draws cannot fill its batch.

With seed 42 on PyTorch 2.9.1, GRPO raised the probability of Paris from 33.3% to 84.6%. DAPO reached 94.2% and drew 165 groups to retain 96. The number of draws, gradient scale and optimization path differ by method. These toy results do not predict language-model performance. One-token replies also make GSPO and GRPO coincide, which is why the separate multiword experiment matters.

## Code map

```mermaid
flowchart LR
    A[Example replies] --> B[Rewards by group]
    C[Sampled cities] --> B
    B --> D[Advantages and masked objectives]
    D --> E[Autograd slopes]
    D --> F[Update three logits]
    F --> C
    E --> G[Experiment results]
    F --> G
    G --> H[Offline HTML explorer]
    G --> I[JSON and terminal output]
```

| File | Role |
| --- | --- |
| `policy.py` | Computes grouped advantages, filters groups, differentiates masked policy objectives and trains a categorical policy. |
| `lab.py` | Builds the six experiments, evaluates reply scores, extracts autograd slopes and exports results. |
| `explorer.html` | Supplies the HTML, CSS and JavaScript template. The exporter embeds computed examples and training histories. Open the generated file. |
| `test_lab.py` | Checks the arithmetic, gradients, masking, exports, sample filtering and training behavior. |
| `requirements.txt` | Declares the sole runtime dependency. |
| `.gitignore` | Excludes local environments, caches, data and generated outputs. |

For larger implementations see [TRL's GRPO trainer](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py), [the Dr. GRPO experiments](https://github.com/sail-sg/understand-r1-zero) and [verl](https://github.com/verl-project/verl). The numerical choices above are explicit so you can compare settings across implementations.
