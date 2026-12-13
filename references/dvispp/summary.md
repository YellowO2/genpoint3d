DVIS++ (arXiv 2312.13305, Wuhan Univ + Skywork AI, code out: zhang-tao-whu/DVIS_Plus, cloned at repo/, also holds DVIS_DAQ).

Read type: the segmenter is Mask2Former (masked attention, see mask2former). Tracker (referring tracker) and refiner work only on query embeddings, never on image features ("Directly modeling ... from the image features of all frames presents unimaginable challenges"). 6 denoising blocks plus 6 temporal decoder blocks. ViT-L uses ViT-Adapter on a frozen DINOv2 with an efficient adapter.

Resolution: VIS trains 320p-640p, infers 480p; VPS trains 480p-800p, infers 720p. Segmenter strides as Mask2Former.

Numbers: VIPSeg VPQ ViT-L online 56.0 (STQ 49.8), offline 58.0; R50 online 41.9. OVIS R50 ablation AP / AP_l / AP_m / AP_h: MinVIS 25.0, final 41.2 / 53.0 / 46.0 / 23.9 (AP_h = heavy occlusion, not size). Referring vs standard cross-attention 32.8 vs 28.3. Cost: segmenter, tracker, refiner trained separately to save memory; tracker cost scales with queries only, not pixels.

How much was read: method, experiments and ablation TeX (grep level). Not read: appendix.
