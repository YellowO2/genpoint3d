"""Step 3.1 fine-tune: teach one stage of the shape layers."""

import faulthandler
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils.data import DataLoader

from genpoint3d.shape.learn.tools.flow_loss import flow_loss
from genpoint3d.shape.learn.LearnSettings import LearnSettings
from genpoint3d.shape.learn.Optimiser import Optimiser
from genpoint3d.shape.learn.save_stage import load_resume, stage_state, write_best, write_stage
from genpoint3d.shape.learn.val_loss import val_loss
from genpoint3d.shape.ShapeLayers import ShapeLayers

DROP_SHARE = 0.1


def learn(train_examples, val_examples, layers: ShapeLayers, settings: LearnSettings, loss_of=flow_loss):
    if len(train_examples) < settings.batch:
        raise ValueError(f"{len(train_examples)} train bodies, fewer than a batch of {settings.batch}")
    device = next(layers.decoder.parameters()).device
    loader = DataLoader(train_examples, batch_size=settings.batch, shuffle=True, num_workers=settings.workers, drop_last=True, persistent_workers=True)
    val_batches = list(DataLoader(val_examples, batch_size=settings.batch, num_workers=settings.workers))
    optimiser = Optimiser(layers.stages[settings.stage], settings.rate)
    step = load_resume(layers, optimiser, settings)
    generator = torch.Generator(device).manual_seed(settings.seed + step)
    logging.info("step %d val %.5f%s", step, val_loss(layers, settings.stage, val_batches, device, loss_of), " (resumed)" if step else "")
    faulthandler.cancel_dump_traceback_later()
    losses, start, best = [], time.time(), float("inf")
    writer, writing = ThreadPoolExecutor(1), None
    while step < settings.steps:
        for batch in loader:
            step += 1
            loss = loss_of(layers, settings.stage, batch, generator, DROP_SHARE)
            norm = optimiser.step(loss)
            losses.append(float(loss))
            if step % settings.every == 0 or step == settings.steps:
                val = val_loss(layers, settings.stage, val_batches, device, loss_of)
                logging.info("step %d train %.5f grad %.3f val %.5f %.2f s/step %.1f GB", step, sum(losses) / len(losses), norm,
                             val, (time.time() - start) / len(losses), torch.cuda.max_memory_allocated() / 1e9)
                losses, start = [], time.time()
                if val < best:
                    best = val
                    if writing is not None:
                        writing.result()
                    writing = writer.submit(write_best, stage_state(layers, optimiser, settings, step), settings)
                    logging.info("best val so far, step %d: %s_best.pt", step, settings.stage)
            if step % settings.save_every == 0 or step == settings.steps:
                if writing is not None:
                    writing.result()
                writing = writer.submit(write_stage, stage_state(layers, optimiser, settings, step), settings, step == settings.steps)
            if step == settings.steps:
                break
    if writing is not None:
        writing.result()
