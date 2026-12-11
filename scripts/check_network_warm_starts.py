import torch

from genpoint3d.CachedClip import CachedClip
from genpoint3d.model import CACHES, START, load_week14, renamed
from genpoint3d.train.Settings import Settings
from genpoint3d.train.model.build_model import build_model

FOLLOW_FIT = START.parent.parent / "points_1000_follow_fit" / "best.pt"


def fit_by_name_and_shape(net, weights):
    own = net.state_dict()
    same = {k: v for k, v in weights.items() if k in own and own[k].shape == v.shape}
    reshaped = [k for k, v in weights.items() if k in own and own[k].shape != v.shape]
    left_out = [k for k in weights if k not in own]
    untaught = [k for k in own if k not in same]
    count = lambda keys, of: sum(of[k].numel() for k in keys)
    print(f"  tensors loaded {len(same)} of the model's {len(own)} ({count(same, own) / count(own, own):.1%} of its numbers); "
          f"same name other shape {len(reshaped)}; checkpoint names the model lacks {len(left_out)}")
    print(f"  untaught groups: {sorted({k.split('.')[0] for k in untaught})}")
    print(f"  reshaped: {reshaped[:12]}")
    return same


def main():
    feat_dim = CachedClip.from_dict(torch.load(next(iter(CACHES)) / "000000.pt", weights_only=False)).feat_dim
    look_back = torch.load(START, map_location="cpu", weights_only=False)
    s = Settings.saved(look_back["args"])
    world = build_model(s, feat_dim)
    load_week14(world, look_back["model"])
    print(f"look_back/best.pt: step {look_back.get('step')}, loads into the current WorldModel (load_week14): yes")

    follow = torch.load(FOLLOW_FIT, map_location="cpu", weights_only=False)
    print(f"points_1000_follow_fit/best.pt: step {follow.get('step')}, keys {sorted(follow)}")
    old = Settings.saved(follow["args"])
    print(f"  settings: world {getattr(old, 'world', 0)}, its own model {type(build_model(old, feat_dim)).__name__}")
    windows = build_model(old, feat_dim)
    missing, unexpected = windows.load_state_dict(follow["model"], strict=False)
    print(f"  into today's PointDiT: missing {missing}, unexpected {unexpected}")
    print("  into today's WorldModel (look_back's settings), by name and shape:")
    fit_by_name_and_shape(world, {renamed(k): v for k, v in follow["model"].items()})


if __name__ == "__main__":
    main()
