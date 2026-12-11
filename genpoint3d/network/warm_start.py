"""Step 2, the network's start: the trained weights a run begins from."""

import os

import torch

import genpoint3d.model as week14

STARTS = {"look_back": week14.START, "points_1000_follow_fit": week14.START.parent.parent / "points_1000_follow_fit" / "best.pt"}
CHOSEN = "NETWORK_START"


def warm_start(net: torch.nn.Module) -> bool:
    start = os.environ.get(CHOSEN)
    if start not in STARTS:
        raise SystemExit(f"set {CHOSEN} to the warm start, one of {list(STARTS)}")
    if start == "look_back":
        return False
    weights = {week14.renamed(k): v for k, v in torch.load(STARTS[start], map_location="cpu", weights_only=False)["model"].items()}
    own = net.state_dict()
    fits = {k: v for k, v in weights.items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(fits, strict=False)
    share = sum(own[k].numel() for k in fits) / sum(v.numel() for v in own.values())
    print(f"{start}: {len(fits)} of {len(own)} tensors loaded, {share:.1%} of the weights; the rest stay look_back's", flush=True)
    return True
