import torch

from genpoint3d.week14.train.Hardware import Hardware
from genpoint3d.week14.train.Losses import Losses
from genpoint3d.week14.train.tools.batch import (
    apd_weight, black_out, fine_inputs, group_pairs, hidden_weight, rigid_pairs,
    seen_at, to_device,
)
from genpoint3d.week14.train.tools.camera import project
from genpoint3d.week14.train.tools.regress import regress_loss
from genpoint3d.week14.train.tools.visibility import visible_target


def learn(model, batch: dict, settings, hardware: Hardware) -> Losses:
    amp = hardware.amp
    b = to_device(batch, hardware.device)
    traj, anchor, vis = b["traj"], b["anchor"], b["visibility"]
    vm = b["view"]
    b["frames"] = black_out(b["frames"], vm)
    mask, w = hidden_weight(vis, apd_weight(b, traj), settings.hidden_loss)
    extra = {}
    if settings.rigid_loss:
        extra.update(pairs=rigid_pairs(b), rigid_weight=settings.rigid_loss)
    if settings.group_loss:
        extra.update(groups=lambda start, end: group_pairs(b, (start, end)),
                     group_weight=settings.group_loss)
    fine = fine_inputs(model, b, amp, grad=True)
    truly = fine["down_known"]
    told = torch.rand(traj.shape[0]) >= settings.down_hidden
    fine["down_known"] = truly & told.to(hardware.device)
    extra.update(down_true=fine["down"], down_scored=truly & ~fine["down_known"], down_weight=settings.down_loss)
    if settings.centre_loss:
        extra.update(centre_true=b["centre"], centre_known=b["centre_known"], centre_weight=settings.centre_loss)
    if settings.vis_loss:
        uv, _ = project(model.lookup_pos(traj.float(), anchor.float()), fine["fine_proj"].float())
        extra.update(visible=visible_target(vis, seen_at(vm, uv)), vis_weight=settings.vis_loss)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        loss, parts = regress_loss(
            model, traj, anchor, mask=mask, weight=w, backward=1 / settings.accum, window=settings.window,
            overlap=settings.overlap, schedule=settings.schedule, vel_weight=settings.vel_loss, **extra,
            context=b["context"], visual_mask=vm, id_card=b["id_card"], patch_xyz=b["patch_xyz"], **fine)
        model.fine.replay(b["frames"], fine["fine_map"])
    return Losses(method=loss.item() / settings.accum, visibility=parts["visibility"].item() / settings.accum,
                  centre=parts["centre"].item() / settings.accum)
