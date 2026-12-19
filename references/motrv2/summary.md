# MOTRv2 (2023): query propagation, own tracks in training

Track queries are propagated serially over short clips (about 5 frames) with full backprop through the chain (tab:qd, l.301-306). Training sees own tracks, so cost is a serial forward and backward over the clip. See also MOTR family. Numbers not extracted beyond that.

Read: method l.301-306, tab:qd.

## Detector proposals as anchors (read 20 Dec 2026)

A frozen YOLOX detects on the whole frame each frame; its boxes become proposal queries that replace MOTR's learned detect queries (l.76, 104, 197-209). Track queries carry identity; a new object enters only through a YOLOX proposal.

tab:hota_summary (DanceTrack): MOTR 51.7 val -> + propagate boxes 57.1 -> + YOLOX and CrowdHuman 63.7 -> + query denoise 64.5 val, 69.9 test; 73.4 test with extra association and ensemble.
tab:yolox (DanceTrack val): YOLOX proposals alone 57.1 -> 60.7 HOTA (DetA 66.2 -> 74.8).
Extra association (l.365): "if only one track exits and another one appears within 20 to 100 frames", they are joined as one.

For us: even the end-to-end query tracker leans on a whole-frame detector each frame; tracks are not searched for in a window.
