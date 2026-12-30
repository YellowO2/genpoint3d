# bash go_shapes.sh <last taught piece> <loop.pt> <out> <steps> [zoom]: the loop taught to mend a build damaged in shape
C=~/scratch/cache; P=$C/blocks_compound_pieces; W=~/outputs/whole_picture; O=$W/$3
T=$(seq -f "$P/%g.pt" -s, 61000 100 $1); T=${T%,}; mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec ~/bin/job flock /tmp/omen_card.lock ~/venvs/fyp/bin/python -u -m genpoint3d.model.mending $T $P/66000.pt,$P/66100.pt $W/compound_5000_longer/8000.pt $2 $O $4 0 "${5:+$C/blocks_compound}" "" "" "" shapes > $O/log.txt 2>&1 < /dev/null
