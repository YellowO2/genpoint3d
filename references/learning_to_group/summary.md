# Learning to Group (2002.06478, ICLR 2020)

A point cloud of one object cut into parts: small pieces first, then a learnt rule merges two pieces at a time, looking only at the pieces. Trained on chair, lamp and storage; tested on 21 unseen kinds.

Mean recall: theirs 43.1 on seen kinds and 38.9 on unseen; PartNet-InsSeg, which sees the whole object, 43.0 and 31.2; WCSeg, not learnt, 37.9 on unseen.

Letting it see more around the pieces helped the seen kinds (chair 47.8 to 50.6) and hurt most unseen ones (dishwasher 31.2 to 26.9, bag 41.6 to 38.1).

For us: small shapes first and grouping later carries over better than cutting the whole, and context is what does not carry over. Synthetic objects, points in, no motion.

Read: method, experiments, tables.
