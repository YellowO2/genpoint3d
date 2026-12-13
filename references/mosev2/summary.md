MOSEv2 (2508.05630, Fudan, code and data out). A VOS benchmark: 5,024 videos, 700k+ masks, with small objects, occlusion, disappear/reappear. Metric J&F-dot with an adaptive boundary term.

Numbers (Table in 5_experiment): 50.2% of masks cover under 0.01 of the frame. Test J&F: SAM2-B+ 46.0, SAM2Long-B+ 47.7, SAMURAI-B+ 46.5, DAM4SAM-B+ 46.2, SAM2-L 49.0. Tricks: MSS +0.4, LVT +0.9; SAM2-B+ 46.0 to 51.5 and SAM2-L 49.7 to 54.4 with training on MOSEv2.
Crop vs whole: all baselines are whole-frame. Resolution: "Limited input resolutions (e.g., 480p in Cutie, 1024p in SAM2) lose fine details" (conclusion). Small objects: Mask Scaling Strategy (scale 7.5, offset -4.0) only. No crop method.
Read: conclusion, dataset section, experiment tables.
