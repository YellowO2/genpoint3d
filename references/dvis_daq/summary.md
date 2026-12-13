DVIS-DAQ (arXiv 2404.00086, Wuhan Univ + Skywork AI, ECCV 2024, code in dvispp/repo/DVIS_DAQ).

Read type: segmenter Mask2Former-style; the tracker sees image information only through cross-attention to the segmenter's queries ("only detects features from Q_Seg through cross-attention"). Dynamic anchor queries handle object emergence and disappearance, so the query count is adaptive.

Numbers (ViT-L): OVIS 53.7 AP (57.1 with refiner); YouTube-VIS 2019 68.3 (69.2 refiner); VIPSeg VPQ 57.4 / STQ 52.0; YouTube-VIS 2022 AP long 42.0. Speed (from the VidEoMT tables): about 4 fps on VIPSeg, 8 fps and 1173 GFLOPs on OVIS.

How much was read: results and tracker description in the TeX (grep). Not checked: the commented AP_s/m/l ablation.
