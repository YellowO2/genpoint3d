OptiPMB (2503.12968): Poisson multi-Bernoulli filter tracker, CTRA motion. nuScenes test AMOTA 0.767 (LargeKernel3D), val 0.741 (CenterPoint).
- Where: detector over whole scene; class gating then distance gate eta_dist around the predicted object.
- Jump: association cost uses position only (the paper says measured velocity and heading are noisy); probabilistic cost with existence and detection probability.
- Re-found: hybrid adaptive birth from high-score unmatched detections and low-score ones; adaptive detection probability keeps occluded tracks. Ablation: birth model +3.0 AMOTA (-36 IDS); all four modules +4.5.
Read: abstract, association and birth sections, ablation text.
