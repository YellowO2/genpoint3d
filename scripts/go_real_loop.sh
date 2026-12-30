# the loop's lesson on real things: bash go_real_loop.sh push | teach <loop.pt> <out> <steps>
C=~/scratch/cache; W=~/outputs/whole_picture; A=$C/scanned_floor_walk_frames_answers.pt; PY="$HOME/bin/job flock /tmp/omen_card.lock $HOME/venvs/fyp/bin/python -u -m genpoint3d.model"
T=$(ls $C/scanned_floor_walk_frames_pieces/*.whole | paste -sd,); U=$(ls $C/scanned_floor_walk_frames_unseen/*.whole | paste -sd,)
case $1 in
push) exec $PY.pushing $T,$U $W/loop_first/block_outs.pt $A 60 $2 ;;
teach) exec $PY.mending $T $U $W/real_on_the_floor_surest/4000.pt $2 $3 $4 0 $C/scanned_floor_walk_frames "" $W/loop_first/block_outs.pt $A ;;
esac
