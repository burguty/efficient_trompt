import argparse
from contextlib import nullcontext
from itertools import islice
from time import perf_counter

import torch

from train import add_arguments, setup


def benchmark(trainer, loader, warmup=9, steps=91):
    if warmup < 0 or steps <= 0 or warmup + steps > len(loader):
        raise ValueError("Check warmup and steps against the number of batches")

    device = trainer.device
    trainer.model.train()
    elapsed = 0.0
    samples = 0
    for i, (x, y) in enumerate(islice(loader, warmup + steps)):
        x, y = trainer.transfer(x, y)

        if i < warmup:
            trainer.train_step(x, y)
            continue

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start = perf_counter()
        trainer.train_step(x, y)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        elapsed += perf_counter() - start
        samples += x.size(0)

    return samples / elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    parser.add_argument("--warmup", type=int, default=9)
    parser.add_argument("--steps", type=int, default=91)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    trainer, loader, _, _ = setup(args.device, args.batch_size, stage=args.stage)
    profiler = torch.profiler.profile() if args.profile else nullcontext()
    with profiler as prof:
        rate = benchmark(trainer, loader, args.warmup, args.steps)

    if args.profile:
        sort = "cuda_time_total" if trainer.device.type == "cuda" else "cpu_time_total"
        print(prof.key_averages().table(sort_by=sort, row_limit=40))

    print(f"{args.stage} | {args.device} | batch size {loader.batch_size} | {rate:.1f} samples/s")
