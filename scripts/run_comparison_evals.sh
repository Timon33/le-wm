#!/usr/bin/env bash
# Re-run eval for several checkpoints under IDENTICAL task sampling, so the
# resulting rollout videos can be laid side by side per episode index.
#
# build_eval_tasks draws the whole episode set with one
# rng.choice(valid_ep_ids, size=num_eval) call, so every run must agree on
# seed, num_eval, goal_offset_steps, eval_budget AND dataset -- otherwise each
# run evaluates different tasks and a side-by-side strip is meaningless.
# num_eval is deliberately small here: alignment needs the runs to *share* the
# value, not for it to be large. These videos are illustrative examples; the
# reported success rates still come from the n=100 evaluation.
#
# Every run must be tagged with its variant, as <run_name>:<kind>. The tag is
# REQUIRED and has no default, because wm.encoder.type defaults to cross_view
# and getting it wrong is not always loud:
#
#   CrossViewViT and CrossViewCameraViT have byte-identical state dicts, so
#   loading a cross_view_camera checkpoint under the default cross_view type
#   succeeds even at strict=True and silently runs the wrong architecture
#   (patch-level global attention instead of camera-token-only). Only
#   cls_bottleneck fails loudly, via cls_token vs cam_token.
#
# 'baseline' additionally restricts the dataset and env to the front camera.
# wm.num_views then follows from the channel count (src/utils.py:252), and the
# episode pool is unchanged because _get_valid_episode_ids keys off episode
# lengths rather than pixel columns -- so the single-view baseline stays
# task-aligned with the multi-view runs.
#
# Usage:  scripts/run_comparison_evals.sh baseline:baseline cvc:cvc multiview_vggt:cv

set -euo pipefail

# Shared sampling parameters -- changing ANY of these invalidates alignment,
# so they must stay identical across every run in one comparison.
SEED=3072
NUM_EVAL=8
NUM_ENVS=8          # == NUM_EVAL, so the whole set runs as a single batch
MAX_VIDEOS=8        # video for every evaluated episode
GOAL_OFFSET=25
EVAL_BUDGET=50

# config/data/ogb_cube.yaml defaults to policy: random, which skips the
# checkpoint load and plans nothing -- the rollouts would be random actions.
# Any non-"random" value loads <checkpoint_dir>/lewm_weights.ckpt (the filename
# is fixed, see get_checkpoint_path); the value only gates the random branch
# and names the videos/ and results/ subdirectory.
POLICY=lewm_weights

# Restricts both the dataset and the env to the front camera only.
SINGLE_VIEW_OVERRIDES=(
    data.dataset.keys_to_merge.pixels=pixels.front_pixels
    ~data.cameras.side_right_pixels
    ~data.cameras.side_left_pixels
    ~data.cameras.wrist_pixels
)

usage() {
    echo "usage: $0 <run_name>:<kind> [<run_name>:<kind> ...]" >&2
    echo "  kind: baseline | cvc | cv | clsbn" >&2
    echo "  e.g. $0 baseline:baseline cvc:cvc multiview_vggt:cv" >&2
    exit 1
}

[ $# -eq 0 ] && usage

for spec in "$@"; do
    run_name="${spec%%:*}"
    kind="${spec#*:}"
    [ "${kind}" = "${spec}" ] && {
        echo "ERROR: '${spec}' is missing its :<kind> tag." >&2
        echo "  The encoder type cannot be guessed: cross_view and" >&2
        echo "  cross_view_camera share a state dict, so a wrong tag loads" >&2
        echo "  cleanly and silently evaluates the wrong architecture." >&2
        usage
    }

    extra=()
    case "${kind}" in
        baseline)
            # V=1, so no cross-view exchange is possible and the encoder type
            # only has to match how the checkpoint was trained.
            extra=(wm.encoder.type=cls_bottleneck "${SINGLE_VIEW_OVERRIDES[@]}")
            echo "=== eval: ${run_name} (baseline, V=1 front camera only) ==="
            ;;
        cvc)
            extra=(wm.encoder.type=cross_view_camera)
            echo "=== eval: ${run_name} (cross-view-camera) ==="
            ;;
        cv)
            extra=(wm.encoder.type=cross_view)
            echo "=== eval: ${run_name} (cross-view) ==="
            ;;
        clsbn)
            extra=(wm.encoder.type=cls_bottleneck)
            echo "=== eval: ${run_name} (cls-bottleneck) ==="
            ;;
        *)
            echo "ERROR: unknown kind '${kind}' in '${spec}'." >&2
            usage
            ;;
    esac

    python main.py +task=eval \
        run_name="${run_name}" \
        data.policy=${POLICY} \
        seed=${SEED} \
        eval.num_eval=${NUM_EVAL} \
        eval.num_envs=${NUM_ENVS} \
        eval.max_videos=${MAX_VIDEOS} \
        eval.goal_offset_steps=${GOAL_OFFSET} \
        eval.eval_budget=${EVAL_BUDGET} \
        "${extra[@]}"
done

cat <<'EOF'

Done. Videos are under <cache>/checkpoints/<run_name>/videos/lewm_weights/.
Keep the <run_name>/<policy>/ nesting when copying them back -- a bare
'lewm_weights' folder loses which variant it came from.

Then stitch (the script gates on expert/goal agreement and refuses
misaligned input):

  python scripts/make_comparison_video.py --episode 0 --out videos/comparison_ep0.mp4 \
      Baseline=videos/baseline/lewm_weights \
      cvc=videos/cvc/lewm_weights \
      cv=videos/multiview_vggt/lewm_weights
EOF
