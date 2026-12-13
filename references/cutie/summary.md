Cutie (2310.12982, CVPR 2024, UIUC/Adobe, code out: hkchengrex/Cutie). Semi-supervised VOS. An object transformer with 16 queries (8 foreground, 8 background) cross-attends to the stride-16 pixel readout, with masked attention, on top of XMem-style pixel memory plus pooled object memory.

Numbers (tab-main-results, tab-running-time, tab-lvos-results): MOSE val J&F 64.0 base, 62.2 small; DAVIS17 val 88.8; YTVOS19 86.1; 36.4 FPS base, 45.5 small; 29.9 FPS with 5 objects. With MOSE training, MOSE 68.3.

Crop or whole image: whole image. Each object reads the whole stride-16 feature map; focus comes from the mask (fg/bg masked attention), not a crop (object_transformer.py, attn_mask of size (bs*num_objects*heads) x queries x HW).
Resolution: short side 480 px (config eval_config.yaml, max_internal_size -1). Backbone ResNet50, ms_dims [1024,512,256], decoder up_dims [256,128,128], upsamples 16 to 8 to 4 with encoder skip features (big_modules.py up_16_8, up_8_4).
Small objects: no special trick. Appendix says tiny objects are not specifically handled. MOSEv2 paper: "Limited input resolutions (e.g., 480p in Cutie ...) lose fine details".
Many objects: objects go in the batch dimension, with shared query encoding and affinity computation; cost is near linear (36.4 to 29.9 FPS at 5 objects). Object interaction in the transformer was tried and dropped.

Read: method, experiments, appendix TeX, the tables above, base.yaml, eval_config.yaml, inference_core.py, object_transformer.py, big_modules.py.
