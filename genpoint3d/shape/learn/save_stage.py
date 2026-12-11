"""Step 3.1 fine-tune: write one stage's taught weights and their EMA, and the state to resume from, while it goes on learning."""

from pathlib import Path

import torch

KEEP_EVERY = 5000


def on_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: on_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(on_cpu(v) for v in value)
    return value


def trained_names(layers, settings):
    return [name for name, p in layers.stages[settings.stage].named_parameters() if p.requires_grad]


def stage_state(layers, optimiser, settings, step):
    weights = on_cpu(layers.stages[settings.stage].state_dict())
    ema = dict(weights)
    ema.update({name: on_cpu(average) for name, average in zip(trained_names(layers, settings), optimiser.ema)})
    return {"stage": settings.stage, "step": step, "weights": weights, "ema": ema, "adam": on_cpu(optimiser.adam.state_dict()),
            "scaler": optimiser.scaler.state_dict(), "clipper": on_cpu(optimiser.clipper.state_dict())}


def write_stage(state, settings, final):
    folder = Path(settings.out_folder)
    folder.mkdir(parents=True, exist_ok=True)
    step = state["step"]
    if step % KEEP_EVERY == 0 or final:
        torch.save({k: state[k] for k in ("stage", "step", "weights", "ema")}, folder / f"{settings.stage}_step{step:06d}.pt")
    torch.save(state, folder / f"{settings.stage}_resume.tmp")
    (folder / f"{settings.stage}_resume.tmp").replace(folder / f"{settings.stage}_resume.pt")


def write_best(state, settings):
    folder = Path(settings.out_folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({k: state[k] for k in ("stage", "step", "weights", "ema")}, folder / f"{settings.stage}_best.tmp")
    (folder / f"{settings.stage}_best.tmp").replace(folder / f"{settings.stage}_best.pt")


def load_resume(layers, optimiser, settings):
    file = Path(settings.out_folder) / f"{settings.stage}_resume.pt"
    if not file.exists():
        return 0
    saved = torch.load(file, map_location="cpu", weights_only=False)
    layers.stages[settings.stage].load_state_dict(saved["weights"])
    optimiser.adam.load_state_dict(saved["adam"])
    optimiser.scaler.load_state_dict(saved["scaler"])
    optimiser.clipper.load_state_dict(saved["clipper"])
    for average, name in zip(optimiser.ema, trained_names(layers, settings)):
        average.copy_(saved["ema"][name])
    return saved["step"]
