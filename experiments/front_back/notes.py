from pathlib import Path

import numpy as np
import torch
from pi4 import Pi4
from pi4.models.layers import patch_positions

OUT = Path.home() / "scratch/cache/front_back"
model = Pi4.from_pretrained().cuda()
photo = np.load(OUT / "photo.npy", mmap_mode="r")
notes = np.lib.format.open_memmap(OUT / "notes.npy", "w+", "f2", (len(photo), 2, 576, 1024))
mean, dev = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
torch.save(model.point_head.state_dict(), OUT / "point_head.pt")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for k in range(0, len(photo), 8):
        x = torch.from_numpy(photo[k:k + 8].copy()).cuda().permute(0, 3, 1, 2).float() / 255
        x = torch.stack([x, x.flip(-1)], 1).flatten(0, 1)
        tokens = model.encoder((x - mean) / dev)
        geometry, _ = model.geometry_decoder(tokens, patch_positions(len(x), 24, 24, "cuda"), len(x), 1)
        notes[k:k + 8] = geometry[:, 5:].float().cpu().numpy().reshape(-1, 2, 576, 1024)
print("notes", notes.shape, flush=True)
