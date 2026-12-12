import logging

import torch

from genpoint3d.week14.train.Gpus import Gpus
from genpoint3d.week14.train.Hardware import Hardware
from genpoint3d.week14.train.Optimiser import Optimiser
from genpoint3d.week14.train.RunningLoss import RunningLoss
from genpoint3d.week14.train.Saver import Saver
from genpoint3d.week14.train.Settings import Settings
from genpoint3d.week14.train.data.Loaders import Loaders
from genpoint3d.week14.train.data.apply_run_settings import apply_run_settings
from genpoint3d.week14.train.data.split_clips import split_clips
from genpoint3d.week14.train.learn import learn
from genpoint3d.week14.train.merge_scores import merge_scores
from genpoint3d.week14.train.model.build_model import build_model
from genpoint3d.week14.train.model.set_up_model import set_up_model
from genpoint3d.week14.train.score.main import score
from genpoint3d.week14.train.score.ScoreSettings import ScoreSettings


def train(settings: Settings, gpus: Gpus):
    hardware = Hardware.pick(settings)
    saver = Saver(settings)
    clips = split_clips(settings.cache, settings.mix)
    clips = apply_run_settings(clips, settings, hardware)
    loaders = Loaders(clips, settings, gpus.rank, gpus.world)
    model = build_model(settings, clips.feat_dim)
    model = set_up_model(model, settings, hardware)
    gpus.same_start(model)
    optimiser = Optimiser(model, settings, hardware)
    first = 1
    if settings.resume:
        state = torch.load(settings.resume, map_location=hardware.device, weights_only=False)
        optimiser.restore(model, state["optimiser"])
        saver.resume(state)
        first = state["step"] + 1
        logging.getLogger(__name__).info(f"resumed from {settings.resume} at step {state['step']}")
    judging = ScoreSettings.of_run(settings, hardware.device, hardware.amp, settings.eval_cutoff, fill=0)
    running_loss = RunningLoss(settings)
    for step in range(first, settings.steps + 1):
        for batch in loaders.micro_batches(settings.accum):
            losses = learn(model, batch, settings, hardware)
            running_loss.add(losses)
        gpus.average_grads(model)
        norm = optimiser.step(model)
        running_loss.step(step, optimiser.lr(), norm)
        if step % settings.save_every == 0:
            gpus.check_same(model)
        if step % settings.val_every == 0 or step == settings.steps:
            optimiser.swap_in_average(model)
            interval = running_loss.interval(step)
            scores = score(model, loaders.val, judging, "val", gpus)
            fit_scores = score(model, loaders.fit, judging, "train", gpus) if loaders.fit is not None else None
            if gpus.lead:
                saver.save(merge_scores(interval, scores, fit_scores), model, clips)
            optimiser.swap_out_average(model)
            if gpus.lead:
                saver.keep_resume(step, optimiser.state(model))
            gpus.wait()
        elif step % settings.save_every == 0 and gpus.lead:
            optimiser.swap_in_average(model)
            saver.keep(model, step)
            optimiser.swap_out_average(model)
            saver.keep_resume(step, optimiser.state(model))


if __name__ == "__main__":
    import sys
    import time

    logging.basicConfig(format="%(message)s", stream=sys.stdout)
    logging.getLogger("genpoint3d").setLevel(logging.INFO)
    settings = Settings.from_command_line()
    gpus = Gpus()
    if not gpus.lead:
        logging.getLogger("genpoint3d").setLevel(logging.WARNING)
    torch.manual_seed(settings.seed + gpus.rank)
    start = time.time()
    train(settings, gpus)
    gpus.close()
    logging.getLogger("genpoint3d").info(
        f"\ndone in {(time.time() - start) / 60:.1f} min -> {settings.out}")
