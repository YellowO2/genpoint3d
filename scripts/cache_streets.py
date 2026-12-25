import torch
from genpoint3d.model.pixel_groups import seen_once
from genpoint3d.model.matches import Matches
from genpoint3d.model.pi4_layers import Pi4Extended
from genpoint3d.model.data import STREET_TRUTH

brain, matches = Pi4Extended().cuda().eval(), Matches().cuda().eval()
names = sorted(p.stem for p in STREET_TRUTH.glob("*.npz"))
with torch.no_grad():
    for done, name in enumerate(names):
        seen_once(brain, matches, name)
        if done % 50 == 0:
            print(done, len(names), name, flush=True)
print("all", len(names), flush=True)
