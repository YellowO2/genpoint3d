# MOTRv2 (2023): query propagation, own tracks in training

Track queries are propagated serially over short clips (about 5 frames) with full backprop through the chain (tab:qd, l.301-306). Training sees own tracks, so cost is a serial forward and backward over the clip. See also MOTR family. Numbers not extracted beyond that.

Read: method l.301-306, tab:qd.
