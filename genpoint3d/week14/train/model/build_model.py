from genpoint3d.week14.train.model.PointDiT import PointDiT


def build_model(settings, feat_dim: int) -> PointDiT:
    a = lambda name, default: getattr(settings, name, default)
    return PointDiT(dim=settings.dim, depth=settings.depth, num_heads=settings.heads, feat_dim=feat_dim,
                    cross_window=a("cross_window", 49), fine_neigh=a("fine_neigh", 32),
                    group_feedback=a("group_feedback", 0),
                    feedback_scale=a("feedback_scale", 1.0),
                    fit_robust=a("fit_robust", 0),
                    fit_fresh=a("fit_fresh", 0.0))
