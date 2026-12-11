from dataclasses import dataclass

import torch


@dataclass
class Hardware:
    device: torch.device
    amp: bool

    @classmethod
    def pick(cls, settings) -> "Hardware":
        device = torch.device(
            f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        amp = settings.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
        return cls(device, amp)
