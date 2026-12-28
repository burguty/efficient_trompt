import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

import baseline
from trompt import ReducedTrompt, Trompt
from trainer import Trainer, BroadcastTrainer, CompiledTrainer, DataParallelTrainer, GraphTrainer


STAGES = {
    "baseline": (baseline.Trompt, Trainer, 8),
    "reduce": (ReducedTrompt, Trainer, 8),
    "shared": (Trompt, Trainer, 8),
    "broadcast": (Trompt, BroadcastTrainer, 8),
    "batch": (Trompt, BroadcastTrainer, 64),
    "compiled": (Trompt, CompiledTrainer, 1024),
    "parallel": (Trompt, DataParallelTrainer, 1024),
    "graph": (Trompt, GraphTrainer, 1024),
}


def add_arguments(parser):
    parser.add_argument("--stage", choices=STAGES, default="baseline")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int)


def load_data(split):
    path = Path("data") / f"{split}_dataset.pt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = f"https://huggingface.co/datasets/puhsu/hw01-data/resolve/main/{path.name}"
        torch.hub.download_url_to_file(url, str(path))

    x, y = torch.load(path, map_location="cpu", weights_only=True)
    return torch.nan_to_num(x), torch.nan_to_num(y)


def setup(device, batch_size=None, trainer_cls=None, *, stage="baseline"):
    model_cls, default_trainer, default_batch = STAGES[stage]
    trainer_cls = trainer_cls or default_trainer
    if batch_size is None:
        batch_size = default_batch

    device = torch.device(device)
    if issubclass(trainer_cls, CompiledTrainer):
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError(f"{stage} requires CUDA")
        torch.cuda.set_device(device.index or 0)

    torch.manual_seed(0)
    x, y = load_data("train")
    mean = y.mean()
    std = y.std()

    dataset = TensorDataset(x, (y - mean) / std)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=trainer_cls.non_blocking, drop_last=trainer_cls.drop_last)

    model = model_cls(n_columns=x.size(1), n_prompts=128, d_model=128, n_cycles=6)
    return trainer_cls(model, device), loader, mean.item(), std.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    trainer, train_loader, mean, std = setup(args.device, args.batch_size, stage=args.stage)
    val_loader = DataLoader(TensorDataset(*load_data("val")), batch_size=1024)

    for epoch in range(1, args.epochs + 1):
        trainer.train_epoch(train_loader)
        mae = trainer.validate(val_loader, mean, std)
        print(f"Epoch {epoch:02} | validation MAE {mae:.5f}")
