import torch
from torch.nn import functional as F


class Trainer:
    optimizer_options = {}
    non_blocking = False
    drop_last = False

    def __init__(self, model, device):
        self.device = torch.device(device)
        self.model = self.prepare_model(model)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=3e-4, weight_decay=1e-5, **self.optimizer_options)

    def prepare_model(self, model):
        return model.to(self.device)

    def transfer(self, x, y):
        x = x.to(self.device, non_blocking=self.non_blocking)
        y = y.to(self.device, non_blocking=self.non_blocking)
        return x, y

    def target(self, y, pred):
        return y.unsqueeze(1).repeat(1, pred.size(1))

    def compute_loss(self, x, y):
        pred = self.model(x)
        return F.mse_loss(pred, self.target(y, pred))

    def train_step(self, x, y):
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.compute_loss(x, y)
        loss.backward()
        self.optimizer.step()

    def train_epoch(self, loader):
        self.model.train()
        for x, y in loader:
            x, y = self.transfer(x, y)
            self.train_step(x, y)

    @torch.inference_mode()
    def validate(self, loader, mean, std):
        self.model.eval()
        error = 0.0
        for x, y in loader:
            pred = self.model(x.to(self.device)).mean(dim=-1) * std + mean
            error += (pred - y.to(self.device)).abs().sum().item()

        return error / len(loader.dataset)


class BroadcastTrainer(Trainer):
    def target(self, y, pred):
        return y.unsqueeze(1).expand_as(pred)


class CompiledTrainer(BroadcastTrainer):
    non_blocking = True
    optimizer_options = dict(fused=True)

    def prepare_model(self, model):
        return torch.compile(super().prepare_model(model))


class AmpTrainer(CompiledTrainer):
    def compute_loss(self, x, y):
        with torch.autocast("cuda", dtype=torch.float16):
            return super().compute_loss(x, y)


class DataParallelTrainer(AmpTrainer):
    def prepare_model(self, model):
        if self.device.index not in (0, None) or torch.cuda.device_count() < 2:
            raise ValueError()

        self.scaler = torch.amp.GradScaler("cuda")
        return torch.compile(torch.nn.DataParallel(model.to(self.device), device_ids=[0, 1]))

    def train_step(self, x, y):
        self.optimizer.zero_grad()
        loss = self.compute_loss(x, y)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()


class GraphTrainer(AmpTrainer):
    drop_last = True
    optimizer_options = dict(fused=True, capturable=True)

    def __init__(self, model, device):
        super().__init__(model, device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.warmup_left = 3
        self.graph = None

    def warmup(self, x, y):
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            super().train_step(x, y)
        current.wait_stream(self.stream)
        self.warmup_left -= 1

    def capture(self, x, y):
        self.static_x = x.clone()
        self.static_y = y.clone()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            super().train_step(self.static_x, self.static_y)

    def train_step(self, x, y):
        with torch.cuda.device(self.device):
            if self.warmup_left:
                return self.warmup(x, y)

            if self.graph is None:
                self.capture(x, y)
            else:
                self.static_x.copy_(x)
                self.static_y.copy_(y)

            self.graph.replay()
