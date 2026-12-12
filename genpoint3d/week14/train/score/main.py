import torch

from genpoint3d.week14.train.score.Predictor import Predictor
from genpoint3d.week14.train.score.ScoreSettings import ScoreSettings
from genpoint3d.week14.train.score.Tally import Tally
from genpoint3d.week14.train.score.track_scores import track_scores
from genpoint3d.week14.train.score.visibility_scores import visibility_scores


@torch.no_grad()
def score(model, loader, judging: ScoreSettings, split: str, gpus=None) -> dict | None:
    predictor = Predictor(model, judging)
    tally = Tally(split)
    for batch in loader:
        prediction = predictor(batch)
        tally.count(prediction)
        tally.add(track_scores(prediction, judging))
        tally.add(visibility_scores(prediction))
    predictor.done()
    if gpus is not None and gpus.world > 1:
        tallies = gpus.gather(tally)
        if not gpus.lead:
            return None
        tally.merge(tallies[1:])
    return tally.mean(judging)
