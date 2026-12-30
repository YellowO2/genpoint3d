# the loop's lesson on real things: bash go_real_loop.sh push | choose | teach <loop.pt> <out> <steps> [shapes|big]
C=~/scratch/cache; W=~/outputs/whole_picture; A=$C/scanned_floor_walk_frames_answers; PY="$HOME/bin/job flock /tmp/omen_card.lock $HOME/venvs/fyp/bin/python -u -m genpoint3d.model"
T=$(ls $C/scanned_floor_walk_frames_pieces/*.pt | paste -sd,); U=$(ls $C/scanned_floor_walk_frames_unseen/*.pt | paste -sd,)
case $1 in
push) exec $PY.pushing $T $U $W/loop_first/block_outs.pt $A.pt 60 ;;
choose) CUDA_VISIBLE_DEVICES= exec ~/bin/job ~/venvs/fyp/bin/python -u -m genpoint3d.model.best_answers $T $U $W/loop_first/block_outs.pt $A.pt ${A}_best.pt ;;
teach) mkdir -p $W/$3; teach() { $PY.mending $T $U $W/real_on_the_floor_surest/4000.pt $2 $W/$3$6 $4 0 $W/loop_first/block_outs.pt ${A}_best.pt $5; }
    teach $1 $2 $3 2 "$5" /try && rm -r $W/$3/try && teach "$@" ;;
esac
