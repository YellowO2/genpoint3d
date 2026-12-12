from torch.utils.data import DataLoader, WeightedRandomSampler

from genpoint3d.week14.train.data.ClipDataset import ClipDataset
from genpoint3d.week14.train.data.Clips import Clips


class Loaders:
    def __init__(self, clips: Clips, settings, rank: int = 0, world: int = 1) -> None:
        how_data = dict(frames=clips.frames, asked=settings.asked, spawn_gap=settings.spawn_gap)
        served = settings.points
        drawn = (dict(sampler=WeightedRandomSampler(clips.weights, len(clips.train)))
                 if clips.weights else dict(shuffle=True))
        self.train = DataLoader(
            ClipDataset(clips.train, served, view=(settings.min_context, settings.max_gap), **how_data),
            batch_size=settings.batch, num_workers=settings.workers, **drawn,
            drop_last=True, persistent_workers=settings.workers > 0,
        )
        self.val = DataLoader(
            ClipDataset(clips.val[rank::world], served, resample=False, query_before=settings.eval_cutoff,
                        **how_data),
            batch_size=settings.batch, shuffle=False, num_workers=settings.workers,
        )
        self.fit = DataLoader(
            ClipDataset(clips.train[: settings.train_eval][rank::world], served, resample=False,
                        query_before=settings.eval_cutoff, **how_data),
            batch_size=settings.batch, shuffle=False, num_workers=settings.workers,
        ) if settings.train_eval else None
        self._stream = None

    def micro_batches(self, count: int):
        if self._stream is None:
            self._stream = self._forever()
        for _ in range(count):
            yield next(self._stream)

    def _forever(self):
        while True:
            yield from self.train
