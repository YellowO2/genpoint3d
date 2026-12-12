"""A 3D point tracker, in two machines that meet at the cache.

    prepare/   raw Kubric clips -> cached clips   python -m genpoint3d.week14.prepare.main
    train/     cached clips -> checkpoints        python -m genpoint3d.week14.train.main

CachedClip is the cache's format, the one
thing both sides share. scripts/ holds the tools around them: evaluation,
visualisation, benchmarks, checks and the cluster's job files.
"""
