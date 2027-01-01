<div align="center">

# Stretch 4 Hierarchical Pure-Vision VLA

**System 2 + System 1 Vision-Language-Action control for mobile manipulation in MuJoCo**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo 3.5](https://img.shields.io/badge/MuJoCo-3.5.0-0D9488?style=flat-square)](https://mujoco.org/)
[![LeRobot 0.4.4](https://img.shields.io/badge/LeRobot-0.4.4-2563EB?style=flat-square)](https://github.com/huggingface/lerobot)
[![SmolVLA 450M](https://img.shields.io/badge/Policy-SmolVLA%20450M-4F46E5?style=flat-square)](https://huggingface.co/lerobot/smolvla_base)
[![Sensors](https://img.shields.io/badge/Sensors-3%C3%97%20RGB%20%2B%20s10%20Only-D97706?style=flat-square)](#architecture)

*Natural-language articulated fridge door opening, gentle `≤ 8.0 N` bottle retrieval across 3 glass shelves (`50–70 mm` diameters), upright counter placement, and flush door closing on Hello Robot Stretch 4—using only onboard RGB cameras and 10-dim proprioception/tactile strain.*

[Demos](#closed-loop-demos) · [Architecture](#architecture) · [Benchmarks](#benchmark-results) · [Key Ideas](#key-ideas--methodology) · [Engineering Journal](JOURNAL.md) · [Quick Start](#quick-start)

</div>

---

## Closed-Loop Demos

All rollouts execute **closed-loop from raw RGB pixels (`overview`, `fridge`, `wrist`) and 10-dim onboard proprioception/strain (`s10`)** with zero privileged simulator state. Click any preview for the full `1924×562` anti-aliased H.264 MP4.

<table>
  <tr>
    <td colspan="2" align="center">
      <b>Full 4-Skill Natural-Language Chain (<code>69 mm</code> Bottle · Lower Shelf · <code>ALL4 = 1</code>)</b><br/>
      <sub><code>"Open the fridge, put the blue bottle upright on the counter, and close the fridge door."</code> — <code>open → retrieve → place → close</code> (2,654 steps)</sub><br/><br/>
      <a href="docs/results/videos/demo_chain4_e000_lower_69mm.mp4">
        <img src="docs/results/videos/preview_chain4_e000.gif" alt="Full 4-skill chain 69mm bottle demo" width="100%"/>
      </a><br/>
      <sub><a href="docs/results/videos/demo_chain4_e000_lower_69mm.mp4">▶ Watch Full-HD MP4 (1924×562 · 30 fps)</a></sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <b>Full 4-Skill Natural-Language Chain (<code>52 mm</code> Bottle · Lower Shelf · <code>ALL4 = 1</code>)</b><br/>
      <sub><code>10.2 mm</code> counter target offset · <code>0.0006°</code> upright · <code>5.77 s</code> dwell · flush door close (2,605 steps)</sub><br/><br/>
      <a href="docs/results/videos/demo_chain4_e012_lower_52mm.mp4">
        <img src="docs/results/videos/preview_chain4_e012.gif" alt="Full 4-skill chain 52mm bottle demo" width="100%"/>
      </a><br/>
      <sub><a href="docs/results/videos/demo_chain4_e012_lower_52mm.mp4">▶ Watch Full-HD MP4 (1924×562 · 30 fps)</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>Skill 3 · <code>open_fridge</code> (<code>15/15 = 100%</code>)</b><br/>
      <sub><code>91.3°</code> open · <code>0.0°</code> bottle disturbance</sub><br/><br/>
      <a href="docs/results/videos/demo_open_fridge_e000_lower_69mm.mp4">
        <img src="docs/results/videos/preview_open_fridge.gif" alt="Open fridge skill demo" width="100%"/>
      </a><br/>
      <sub><a href="docs/results/videos/demo_open_fridge_e000_lower_69mm.mp4">▶ Full-HD MP4</a></sub>
    </td>
    <td width="50%" align="center">
      <b>Skill 4 · <code>close_fridge</code> (<code>15/15 = 100%</code>)</b><br/>
      <sub><code>0.0°</code> flush shut · <code>0.0°</code> bottle disturbance</sub><br/><br/>
      <a href="docs/results/videos/demo_close_fridge_e000_lower_69mm.mp4">
        <img src="docs/results/videos/preview_close_fridge.gif" alt="Close fridge skill demo" width="100%"/>
      </a><br/>
      <sub><a href="docs/results/videos/demo_close_fridge_e000_lower_69mm.mp4">▶ Full-HD MP4</a></sub>
    </td>
  </tr>
</table>

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="System 2 + System 1 Hierarchical Pure-Vision VLA Architecture" width="100%"/>
</p>

The system separates long-horizon language reasoning (**System 2**), visual-motor skill execution (**System 1**, 4 Hz flow-matching chunks), and high-rate tactile/odometry compliance (**20 Hz onboard layer**):

- **System 2 (`pipeline/s2_planner.py`):** `Qwen2.5-0.5B-Instruct` (or deterministic symbolic parser) + precondition guard translates free-form instructions into validated skill plans.
- **System 1 (`pipeline/s2_train_skill.py`):** Three dedicated, single-manifold 450M SmolVLA checkpoints (`s2_door`, `M1-R0`, `s2_place`) with unfrozen SigLIP (`86.4M`), SmolVLM2 (`263.7M`), and Action Expert (`99.9M`) trained via `K=4` batched flow matching, differential LR (`0.1× / 0.3× / 1.0×`), SDPA, and `WarmupEMA 0.995`.
- **20 Hz Onboard Layer (`pipeline/s2_handoff.py`, `pipeline/s2_eval_cloud.py`):** Skill completion detectors, motor-strain carry-grip compliance (`[5.3, 6.8] N`), and inter-skill docking/stow trims reading strictly `s10` (wheel odometry, joint encoders, and finger motor strain).

Full architectural specification and ablations: **[docs/SYSTEM2_ARCHITECTURE.md](docs/SYSTEM2_ARCHITECTURE.md)**.

---

## Benchmark Results

Every evaluation enforces unmodified MuJoCo physics and task contracts (`<= 8.0 N` gentle retrieval with `1.0 s` hold / `< 5 mm` slip; upright `<= 5°` placement with `2.0 s` dwell / `0` robot contacts / `>= 5 cm` clearance / `<= 11 cm` marker margin; hinged door `>= 82°` open / `<= 4°` flush shut with `<= 8°` bottle disturbance) on held-out scenes and unseen language paraphrases.

| Task / System | Environment | Eval Set | Verified Result | Notes |
|---|---|---|---:|---|
| **System 2 Planner + Precondition Guard** | Symbolic / `Qwen2.5-0.5B` | 12 NL queries | **12/12 (100%)** / **11/12 (91.7%)** | Enforces preconditions & removes redundant skills |
| **Pure-Vision Retrieval (`Stage 3` 450M, `replan=2`)** | `DirectBottleEnv` | `60-case` (`dev30+unseen30`) | **53/60 (88.3%)** | `60/60` grasps · `0.000 Ns` max fixture · `0/5` blind-camera proof |
| **Skill 1 (`M1-R0`) + Onboard Handoff** | `DirectBottleEnv` | `dev15` | **15/15 (100.0%)** | `15/15` retrieval & `15/15` onboard `s10` handoff (`0` FP, `0` misses) |
| **End-to-End `S1 → S2` (`retrieve → place_counter` v2)** | `DirectBottleEnv` | `dev15` | **11/15 (73.3%)** | **Middle `5/5 (100%)`**, Lower `3/5`, Upper `3/5`; **+40 pts** over monolithic `M1-R0` (`33.3%`), **+60 pts** over v1 (`13.3%`) |
| **Standalone `open_fridge` (Door v2)** | `HingedFridgeEnv` | `dev15` | **15/15 (100.0%)** | `82.3°–92.8°` open · `0.0°` bottle tilt on all 15 |
| **Standalone `close_fridge` (Door v2)** | `HingedFridgeEnv` | `dev15` | **15/15 (100.0%)** | `-0.0°` flush shut · `0.0°` bottle tilt on all 15 |
| **Full 4-Skill Chain (`open → retrieve → place → close`)** | `HingedFridgeEnv` | `dev15` | `open` **15/15 (100%)** · `ret` **7/15 (`7/8` after clean park)** · `place` **3/15** · **`ALL4` 2/15 (13.3%)** | End-to-end 4-skill closed-loop execution from one NL prompt (`e000_lower_69mm`, `e012_lower_52mm`) |

---

## Key Ideas & Methodology

<p align="center">
  <img src="docs/assets/training_methodology.svg" alt="Key Ideas and Empirical Progression" width="100%"/>
</p>

1. **Causal-Confusion Fix & Contact-Phase Residual PPO:** Masking 11 action-echo state channels and focusing Residual PPO strictly on contact/extraction lifted 3-shelf state retrieval from `68.3%` (BC) to **`95.0%` (`57/60`)**, matching the privileged scripted oracle before visual distillation.
2. **Single-Manifold Skill Decomposition:** Mixing conflicting transport manifolds (`+4.5 cm` vs `+11 cm`) collapsed monolithic flow-matching to `8.3%`. Locking canonical geometry per dedicated skill (`pext = 0.28`, `0.495` open, `-0.16 m` retract) drove `S1 → S2` from `13.3%` to **`73.3%`**.
3. **Bit-Exact Pixel-Parity Gating:** Storing compact physics `qpos` bundles (`~99 MiB` for 480 episodes) and rendering via `mujoco.mj_forward` (`7,100 img/s` on GPU EGL) with an automated `abs_diff <= 2.0 / 255` live-env check (`0.000` verified) permanently eliminated silent camera/lighting mismatch bugs.
4. **4 Hz Semantic Planning + 20 Hz Onboard Tactile Compliance:** Keeping master weights in `fp32` under `bf16` autocast (fixing a 7× inference drop) while delegating sub-second carry grip stability to a 20 Hz `s10` strain regulator bridged the control-rate gap without simulator cheats.

Read the full month-long experimental story—including negative results, alternatives rejected, and forensic diagnostics—in **[JOURNAL.md](JOURNAL.md)**.

---

## Repository Structure

```text
pipeline/      RL teachers (Stage 2), RL-to-VLA distillation (Stage 3/M1), System 2 planner,
               onboard s10 handoffs, SmolVLA skill trainers, pixel-parity verifier, evaluators
sim_door/      Non-destructive MjSpec articulated hinged glass fridge env, door teachers,
               parallel hardware-EGL qpos renderer (mj_forward), and 4-skill oracle test
cloud/         Compact qpos bundle packer, automated training pipelines, local eval scripts
docs/          Architecture report (SYSTEM2_ARCHITECTURE.md), vector diagrams (docs/assets/),
               verified benchmark JSONs (docs/results/), and HD 3-cam demos (docs/results/videos/)
JOURNAL.md     Full chronological engineering journal across Stages 0–4 and System 2
```

Large datasets and 450M checkpoints are hosted separately on Hugging Face Hub (`stretch4-smolvla-450m-m1`, `stretch4-smolvla-450m-s2-place`, `stretch4-smolvla-450m-s2-door`, `stretch4-s2-place-data`, `stretch4-s2-door-data`).

---

## Quick Start

```bash
# Verify pixel parity between offline-rendered dataset and live MuJoCo (abs_diff <= 2.0)
python pipeline/s2_verify_pixel_parity.py --mode door --data-dir <data_dir> --project-root <sim_root>

# Benchmark System 2 natural-language planner + precondition guard
python pipeline/s2_planner.py --benchmark

# Run closed-loop 4-skill chain evaluation (VRAM-safe for 8 GB GPUs via --low-vram)
python pipeline/s2_eval_cloud.py --mode chain4 --onboard-strain-guard --low-vram \
    --project-root <sim_root> --models-dir <sim_root>/models --region <region.json> \
    --processor <smolvlm2_dir> --skill1-ckpt <m1_ckpt> --skill2-ckpt <place_ckpt> --door-ckpt <door_ckpt> \
    --output docs/results/eval_chain4.json
```

## Licenses

Robot and scene assets derive from Hello Robot's [stretch4_mujoco](https://github.com/hello-robot/stretch4_mujoco) under the Clear BSD License (see `licenses/`). SmolVLA and LeRobot are Apache-2.0.
