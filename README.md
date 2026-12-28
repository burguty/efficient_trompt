# Efficient Trompt

I investigated how the order of tensor operations, batch size and GPU execution strategy affected training throughput in a modified implementation of [Trompt](https://arxiv.org/abs/2305.18446). At a fixed batch size of 8, throughput increased from **13.8 to 362.0 samples/s**. The highest throughput across all configurations was **6,670 samples/s**.

## Baseline and measurement procedure

I instrumented [the baseline implementation](baseline.py) with PyTorch profiler labels and ran 100 training steps at a batch size of 8. I excluded the first nine steps from the timing results, leaving 91 steps and 728 samples. To account for asynchronous GPU execution, I called `torch.cuda.synchronize()` before and after each timed step.

![Baseline profiler output with TromptCell/out near the top](assets/baseline-profile.png)

![Baseline throughput of 13.8 samples per second](assets/baseline.png)

Within the cell, `TromptCell/out` accounted for the largest share of CUDA time. Consequently, I focused on the operations involved in computing the cell output.

## Pooling before expansion

The baseline implementation expands each feature embedding across 128 prompts before computing a weighted sum over columns.

```python
x_emb = x_emb.unsqueeze(1) + self.dense_expand(x_emb.unsqueeze(-1)).permute(0, 3, 1, 2)
x_out = (mask.unsqueeze(-1) * x_emb).sum(dim=2)
```

This sequence produces an intermediate tensor of shape `[batch, prompts, columns, width]`. The affine structure of the expansion allows the reduction over columns to precede the expansion. For a given prompt, `dense_expand` applies the same weight $w$ and bias $b$ to every column. Since the softmax normalizes the mask over columns, the weights $m_i$ sum to one. Therefore, the following identity holds for each embedding coordinate.

$$
\sum_i m_i (x_i + w x_i + b) = (1 + w) \sum_i m_i x_i + b.
$$

I used this identity to apply the scale and bias directly to the pooled tensor of shape `[batch, prompts, width]`.

```python
pooled = torch.einsum("bpn,bnd->bpd", mask, x_emb)
scale = 1 + self.dense_expand.weight
return pooled * scale + self.dense_expand.bias[:, None]
```

<details>
<summary>My original derivation (in Russian)</summary>

![Handwritten derivation of the weighted sum](assets/expansion-notes.jpg)

</details>

After this change, `TromptCell/out` accounted for a smaller share of CUDA time. Throughput increased from **13.8 to 246.4 samples/s**.

![Profiler output after moving the expansion past the reduction](assets/reduce-profile.png)

![Throughput after the first rewrite](assets/reduce.png)

## Sharing the importance mask across samples

To determine whether the importance mask varied across samples, I traced the argument `prev_cell_out` to its definition in `Trompt.forward`.

```python
x_prompt = self.prompt.unsqueeze(0).repeat(x.shape[0], 1, 1)
```

Each cell receives the same learned prompt, which the baseline replicates across the batch. Since the column embeddings are also independent of the input sample, each cell computes the same mask for every sample in a batch. I removed the batch dimension from the prompt and partitioned the projection matrix into two blocks. Rather than concatenating the inputs before projection, I projected them independently and summed the results.

```python
w1, w2 = self.dense_imp.weight.chunk(2, dim=1)
x_prompt = self.ln_prompt(self.emb_prompt) @ w1.T + prompt @ w2.T
x_prompt = x_prompt + self.dense_imp.bias + self.emb_prompt
```

Now, each cell computes a single mask of shape `[prompts, columns]` per batch. The corresponding reduction is `torch.einsum("pn,bnd->bpd", mask, x_emb)`.

<details>
<summary>My notes on the prompt projection and mask (in Russian)</summary>

![Handwritten notes on splitting the projection and sharing the mask](assets/prompt-notes.jpg)

</details>

The downstream head operating only on the last two dimensions, I stacked the outputs of all six cells and evaluated the head once per batch.

```python
outputs = torch.stack([cell(x, self.prompt) for cell in self.tcells], dim=1)
return self.tdown(outputs).squeeze(-1)
```

Sharing the mask and batching the downstream computation increased throughput to **340.9 samples/s**.

![Throughput with a shared mask and a single downstream call](assets/shared.png)

## Broadcasting the regression target

All six cycles use the same regression target. I replaced `repeat` with `expand_as` to avoid allocating a separate copy of the target for each cycle.

```python
loss = F.mse_loss(pred, y.unsqueeze(1).expand_as(pred))
```

With the batch size held constant at 8, throughput increased to **362.0 samples/s**.

![Throughput after broadcasting the target](assets/broadcast.png)

## Effect of batch size on throughput

To assess how batch size affected training throughput, I evaluated a range of batch sizes on a single GPU. Among the values tested, a batch size of **64** yielded the highest throughput (**1,769.7 samples/s**).

![Throughput at batch size 64](assets/batch.png)

## Data parallelism and CUDA Graphs

For the GPU experiments, I increased the batch size to 1,024 and enabled `torch.compile`, fused AdamW, pinned memory and non-blocking transfers. Then, I distributed the workload across two GPUs using `nn.DataParallel` with FP16 autocast and gradient scaling. I recorded throughput only for the combined configuration, which processed **4,390.3 samples/s**.

![Two GPUs with DataParallel and AMP reached 4,390.3 samples per second](assets/parallel.png)

For the final experiment, I used a single GPU and retained `torch.compile` and FP16 autocast. I disabled gradient scaling and followed the [PyTorch CUDA Graphs example](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) to capture the forward pass, backward pass and optimizer update in a single graph. For each subsequent batch, I copied the inputs into preallocated buffers and replayed the graph.

![Single GPU with CUDA Graphs reached 6,670.0 samples per second](assets/graph.png)

The single-GPU configuration achieved **6,670.0 samples/s**. Because the two configurations also differed in GPU count and gradient scaling, the contribution of CUDA Graphs alone cannot be determined from this comparison.

## Results

The table summarizes the measurements from my original report. All speedups are relative to the baseline throughput of 13.8 samples/s. The experiments measured throughput and did not establish how long each configuration took to reach a given validation error.

| Stage | Batch size | Samples/s | Speedup reported |
| --- | ---: | ---: | ---: |
| `baseline` | 8 | 13.8 | 1× |
| `reduce` | 8 | 246.4 | 17.8× |
| `shared` | 8 | 340.9 | 24.7× |
| `broadcast` | 8 | 362.0 | 26.23× |
| `batch` | 64 | 1,769.7 | 128.23× |
| `parallel` | 1024 | 4,390.3 | 318.1× |
| `graph` | 1024 | 6,670.0 | 483.3× |

## Running the experiments

```sh
pip install -r requirements.txt
python benchmark.py --stage baseline --profile
python benchmark.py --stage reduce --profile
python benchmark.py --stage shared
python benchmark.py --stage broadcast
python benchmark.py --stage batch
python benchmark.py --stage compiled
python benchmark.py --stage parallel
python benchmark.py --stage graph
```

The scripts download the data to `data/` on first use. The benchmark excludes data loading and transfer to the GPU. Use `--profile` to print the profiler table. Profiling adds overhead. The two final runs each processed 93,184 samples in 91 steps, corresponding to a batch size of 1,024. The saved training script specifies a batch size of 512. To use that setting and evaluate validation MAE after each epoch, run `python train.py --stage graph --batch-size 512`.
