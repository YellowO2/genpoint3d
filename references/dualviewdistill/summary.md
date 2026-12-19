DualViewDistill (2510.10287): camera only, Sparse4Dv3-style head with PV and BEV features plus DINOv2 BEV map distillation. Test AMOTA 0.669 (StreamPETR +1.6, Sparse4Dv3 +2.6); val VoV-99 0.663 vs 0.650.
- Where: no search window. Instances from last frame are propagated: anchor moved by last-frame velocity then ego pose (3_method, Temporal Modeling and Tracking); cross-attention to them; plus top-k new queries.
- Jump: anchor motion by predicted velocity; deformable sampling at the projected anchor.
- Re-found: ID stays if the propagated query gives a confident detection; high-confidence new queries get new IDs. No explicit association. In Sparse4Dv3 (sparse4dv3/source/Paper.tex, Algorithm tracking): threshold T=0.25, decay S=0.6 so a non-detected instance keeps living at c*S.
- Sparse4Dv3 test AMOTA 0.574, IDS 669; val 0.567 vs DQTrack 0.407.
- StreamPETR tracking is the CenterPoint scheme (greedy centre match with velocity), per this paper's related work.
Read: related work, tracking method, results text. LiAuto-Track not found.
