import torch
import torch.nn as nn
import copy
from typing import Optional

class ModelEMA(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        device: Optional[torch.device] = None,
        fp32_params: bool = False,
        copy_buffers: bool = True,
        warmup_steps: int = 500,
    ):
        super().__init__()
        # deep copy the model to create the EMA shadow
        self.module = copy.deepcopy(model).eval()
        if device is not None:
            self.module.to(device)

        # EMA params are not trainable; optional fp32 master copy
        for p in self.module.parameters():
            p.requires_grad_(False)
            if fp32_params:
                p.data = p.data.float()

        # settings
        self.decay = float(decay)
        self.copy_buffers = copy_buffers
        self.num_updates = 0
        self.warmup_steps = int(warmup_steps)

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1

        # decay warmup: start smaller, ramp up to target decay
        d = self.decay
        if self.warmup_steps > 0 and self.num_updates <= self.warmup_steps:
            # increases from ~1/warmup_steps up to 1, then capped by self.decay
            d = min(self.decay, (1.0 + self.num_updates) / (self.warmup_steps + self.num_updates))

        # EMA for parameters
        ema_params = dict(self.module.named_parameters())
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            mp = ema_params.get(name, None)
            if mp is None:
                continue  # defensive: param not found (wrappers, etc.)
            src = p.detach()
            if mp.dtype != src.dtype:
                src = src.to(mp.dtype)
            mp.mul_(d).add_(src, alpha=1.0 - d)

        # Copy buffers (e.g., BatchNorm running stats)
        if self.copy_buffers:
            ema_bufs = dict(self.module.named_buffers())
            for name, b in model.named_buffers():
                mb = ema_bufs.get(name, None)
                if mb is None:
                    continue
                src = b
                if mb.dtype != b.dtype:
                    src = b.to(mb.dtype)
                mb.copy_(src)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        return self.module.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True):
        return self.module.load_state_dict(state_dict, strict=strict)


def save_ckpt(path, ema, model=None, optimizer=None, scaler=None, epoch=0, step=0, **extra):
    ckpt = {
        "epoch": epoch,
        "model_state_dict": ema.state_dict(),
        "raw_model_state_dict": model.state_dict() if model else None,
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "ema_decay": getattr(ema, "decay", None),
        "ema_updates": getattr(ema, "num_updates", 0),
    }
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    if step:
        ckpt["step"] = step
    ckpt.update(extra)
    torch.save(ckpt, path)


def load_ckpt_for_resume(path, model, device, optimizer=None, scaler=None):
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)

    raw_state = ckpt.get("raw_model_state_dict") or ckpt.get("model")
    if raw_state is None:
        raw_state = ckpt["model_state_dict"]
    model.load_state_dict(raw_state)

    ema_decay = ckpt.get("ema_decay", 0.999)
    ema = ModelEMA(model, decay=ema_decay, device=device)
    ema_state = ckpt.get("model_state_dict") or ckpt.get("ema")
    ema.load_state_dict(ema_state)
    ema.num_updates = ckpt.get("ema_updates", 0)

    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    return ema, ckpt
