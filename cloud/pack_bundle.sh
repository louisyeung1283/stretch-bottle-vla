#!/usr/bin/env bash
set -euo pipefail

OUT="${1:-$HOME/ros2_projects/stretch4-hierarchical-vla/stretch4_cloud_bundle.tar.gz}"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

REPO="$HOME/ros2_projects/stretch4-hierarchical-vla"
PROJ="$HOME/ros2_projects/stretch4_mujoco/mobile_bc_teaching_v1"

mkdir -p "$STAGE/workspace/stretch4-hierarchical-vla" \
         "$STAGE/workspace/mobile_bc_teaching_v1/full_task_demos_v1/outputs/spread_v1" \
         "$STAGE/workspace/mobile_bc_teaching_v1/cap_perception_v1"

rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='*.Zone.Identifier' \
  "$REPO/pipeline" "$REPO/cloud" "$REPO/PLAN.md" "$STAGE/workspace/stretch4-hierarchical-vla/"

rsync -a --exclude='__pycache__' --exclude='*.Zone.Identifier' --exclude='*.pyc' \
  "$PROJ"/*.py "$STAGE/workspace/mobile_bc_teaching_v1/"

rsync -a --exclude='__pycache__' --exclude='*.Zone.Identifier' --exclude='*.pyc' \
  "$PROJ/models" "$STAGE/workspace/mobile_bc_teaching_v1/"

mkdir -p "$STAGE/workspace/mobile_bc_teaching_v1/datasets"
rsync -a --exclude='__pycache__' --exclude='*.Zone.Identifier' --exclude='*.pyc' \
  "$PROJ/datasets/stretch_mobile_demos_generated_v2" "$STAGE/workspace/mobile_bc_teaching_v1/datasets/"

rsync -a --exclude='__pycache__' --exclude='*.Zone.Identifier' --exclude='*.pyc' \
  "$PROJ/cap_perception_v1"/*.py "$STAGE/workspace/mobile_bc_teaching_v1/cap_perception_v1/"

rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='evidence' --exclude='watch_*' --exclude='*.Zone.Identifier' \
  "$PROJ/goal_imitation_v1" "$STAGE/workspace/mobile_bc_teaching_v1/"

rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='outputs' --exclude='evidence' --exclude='*.Zone.Identifier' \
  "$PROJ/full_sequence_rl_v1" "$STAGE/workspace/mobile_bc_teaching_v1/"

rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='evidence' --exclude='local_build_01' --exclude='*.Zone.Identifier' \
  "$PROJ/diameter_placement_v1" "$STAGE/workspace/mobile_bc_teaching_v1/"

rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='outputs' --exclude='evidence' --exclude='local_*' --exclude='*.Zone.Identifier' \
  "$PROJ/rl_bridge_v1" "$STAGE/workspace/mobile_bc_teaching_v1/"

mkdir -p "$STAGE/workspace/mobile_bc_teaching_v1/full_task_demos_v1/stage_v1"
rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='*.Zone.Identifier' \
  "$PROJ/full_task_demos_v1"/*.py \
  "$PROJ/full_task_demos_v1/learning" \
  "$PROJ/full_task_demos_v1/spread_v1" \
  "$PROJ/full_task_demos_v1/licenses" \
  "$PROJ/full_task_demos_v1/docs" \
  "$STAGE/workspace/mobile_bc_teaching_v1/full_task_demos_v1/"

rsync -a --exclude='__pycache__' --exclude='*.pyc' --exclude='*.Zone.Identifier' \
  "$PROJ/full_task_demos_v1/stage_v1"/*.py \
  "$STAGE/workspace/mobile_bc_teaching_v1/full_task_demos_v1/stage_v1/"

cp "$PROJ/full_task_demos_v1/outputs/spread_v1/region.json" \
  "$STAGE/workspace/mobile_bc_teaching_v1/full_task_demos_v1/outputs/spread_v1/region.json"
cp "$PROJ/full_task_demos_v1/checkpoints/smolvla_base/pins.json" \
  "$STAGE/workspace/stretch4-hierarchical-vla/cloud/smolvla_pins.json"

tar -czf "$OUT" -C "$STAGE" workspace
ls -lh "$OUT"
echo "Bundle ready: $OUT"
