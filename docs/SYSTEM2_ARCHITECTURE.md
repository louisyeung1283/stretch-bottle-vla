# System 2 + System 1 Hierarchical Pure-Vision VLA Architecture

Design, controlled ablations, empirical results, and reproducibility details for the 4-skill Stretch 4 mobile manipulation system in MuJoCo.

![Stretch 4 Hierarchical VLA Architecture](assets/architecture.png)

---

## 1. Benchmark Results (`dev15` & 60-Case Held-Out Scenes, Unseen Paraphrases)

All evaluations run closed-loop under unmodified MuJoCo physics and task monitors:
- **Gentle Retrieval (`MobileTaskMonitorV3`):** `>= 1.0 s` continuous hold, `< 5 mm` slip, bilateral contact `> 0.5 N`, peak finger force `<= 8.0 N` during hold, bottle cleared `+3 cm` above shelf and `+1 cm` past fridge front.
- **Upright Placement (`PlacementMonitor`):** `retrieval_success == True`, `>= 2.0 s` continuous dwell on counter, gripper open `>= 0.25`, `0` robot contacts, `>= 5 cm` gripper clearance, upright `<= 5°`, footprint within `11 cm` target margin.
- **Articulated Door (`DoorTaskMonitor`):** `>= 82°` open (`open_fridge`) and `<= 4°` flush shut (`close_fridge`) held for `1.0 s`, `<= 8°` bottle tilt disturbance.

### A. Bottle Retrieval & Counter Placement (`DirectBottleEnv`, 3 Shelves, 50–70 mm Bottles)

| Policy / Architecture | Eval Set | Valid | Grasp | Retrieved | Onboard Handoff | Full-Task Success | Key Finding |
|---|---|---:|---:|---:|---:|---:|---|
| Stage 1 Unfrozen-VLM SmolVLA (wrist-unmasked) | `eval30` | `30/30` | `0/30` | `0/30` | — | `0/30` (0.0%) | Passive wrist `std=8e-5` caused `+24σ` OOD state explosion |
| Stage 3 450M Pure-Vision Retrieval (`step_010000_ema`, `replan=2`) | `60-case` | `60/60` | **`60/60` (100%)** | **`53/60` (88.3%)** | — | — | `0.000 Ns` max fixture across all 60 cases; beats State BC (`68.3%`) by `+20 pts`; `0/5` blind-camera check |
| Monolithic **M1-R0** (15k EMA, RL-compressed) | `dev15` | `15/15` | `15/15` (100%) | `12/15` (80.0%) | — | `5/15` (33.3%) | Strong retrieval (`14/15` on `retrieve_hold`), but 1,200-step monolithic chaining suffers phase dilution |
| Monolithic **M1-R1** (6k EMA, 55/45 mixed DAgger) | `e000–e011` | `12/12` | `11/12` (91.7%) | `7/12` (58.3%) | — | `1/12` (8.3%) | **Controlled negative result:** mixing `+4.5 cm` and `+11 cm` transport demos induced bimodal flow averaging |
| Hierarchical **S1 → S2 v1** (8k EMA, `pext ∈ [0.24, 0.34]`, raw 4 Hz grip) | `dev15` | `15/15` | `15/15` (100%) | **`15/15` (100%)** | **`15/15` (100%)** | `2/15` (13.3%) | Isolated arm OOD extension (`0.433`), narrow `0.40` fingertip drag, and 4 Hz turn-slip decay |
| **Hierarchical S1 → S2 v2** (9.5k EMA, canonical `pext=0.28`, `0.495` open, `-0.16 m` retract, `counter_recovery`, 20 Hz `s10` strain guard) | `dev15` | **`15/15`** | **`15/15` (100%)** | **`15/15` (100%)** | **`15/15` (100%)** | **`11/15` (73.3%)** | **+60.0 pts (5.5×) over v1; +40.0 pts over monolithic `M1-R0`.** Middle `5/5 (100%)`, Lower `3/5`, Upper `3/5`; `0.000 Ns` fixture on all 11 wins |

Source JSON: [eval_s1_s2_v2_dev15_guard1.json](results/eval_s1_s2_v2_dev15_guard1.json)

### B. Articulated Hinged Fridge Door (`HingedFridgeEnv`, 3 Shelves, 50–70 mm Bottles)

| Skill / Experiment | Eval Set | Success | Final Door Angle | Bottle Tilt | Key Finding |
|---|---|---:|---:|---:|---|
| Door v1 (`mj_kinematics` bug — skipped `mj_camlight`) | `dev15` (stopped at 9) | `0/9` (0.0%) | `0.0°–1.2°` | — | Moving cameras froze at `(0,0,0)` (`abs_diff = 126–200`); fixed to `mj_forward` + automated `abs_diff <= 2.0` gate |
| **Door v2 — `open_fridge`** (4k EMA, `abs_diff = 0.000`) | `dev15` | **`15/15` (100.0%)** | `82.3°–92.8°` | `0.0°` (all 15) | Handle grasp, hinge arc pull, northern clearance, and Skill 1 ready-pose park |
| **Door v2 — `close_fridge`** (4k EMA, 50% post-counter / 50% front) | `dev15` | **`15/15` (100.0%)** | `-0.0°` (all 15) | `0.0°` (all 15) | Flush door closure in `231–301` steps from both counter and front-of-fridge starts |
| **Combined Standalone Door v2 (`open + close`)** | `dev15` (`30` rollouts) | **`30/30` (100.0%)** | — | `0.0°` (all 30) | Verified with HD 3-camera rollouts in [docs/results/videos/](results/videos/) |

Source JSON: [eval_door_v2_dev15.json](results/eval_door_v2_dev15.json)

### C. System 2 Language Planner & Full 4-Skill Chaining (`chain4` `dev15`)

| Evaluation | Eval Set | Result | Breakdown |
|---|---|---|---|
| **System 2 Planner + Precondition Guard** (`pipeline/s2_planner.py`) | 12 NL commands | **`12/12` (100%)** symbolic / **`11/12` (91.7%)** `Qwen2.5-0.5B` | Deterministic guard enforces physical preconditions and deduplicates redundant skills (`~0.5 s/query`) |
| **Zero-Shot 4-Skill Chain** (Door B1 + `M1-R0` + Doorless Place v2) | `dev15` | `open`: **15/15**; `ret`: `2/15`; `place`: `0/15`; `ALL4`: `0/15` | Exposed cross-boundary parking drift into `M1-R0` and open-door visual shift in `s2_place` |
| **Polished 4-Skill Chain** (Door B2b `val=0.00990` + `M1-R0` + Place Hinged `val=0.00573` + onboard seams) | `dev15` | `open`: **15/15 (100%)**; `ret`: **7/15 (46.7%; `7/8 = 87.5%` after clean park)**; `place`: **3/15 (`3/7 = 42.9%` cond.)**; **`ALL4`: 2/15 (13.3%)** | End-to-end 4-skill execution on both `69 mm` (`e000_lower_69mm`, `2,654` steps) and `52 mm` (`e012_lower_52mm`, `2,605` steps, `10.2 mm` center offset, `0.0006°` upright). Remaining misses: `7/15` tight-start `open_fridge` door-return stalls, `2/7` tilted grasps (`22°–25°`) from open-door visual shift in `M1-R0`, `1/7` clearance timeout (`e010`, upright `0.001°` at `13.4 mm`), `1/3` `close_fridge` at `5.8°` vs `<= 4.0°` (`e006`) |

Source JSONs: [eval_chain4_v2_dev15.json](results/eval_chain4_v2_dev15.json), [eval_chain4_polished_dev15.json](results/eval_chain4_polished_dev15.json)

---

## 2. Core Methodology & Key Ideas

![Key Engineering Principles & Empirical Benchmark Progression](assets/methodology.png)

### Zero-Cheat Onboard Sensing Contract
Every inter-skill handoff detector (`pipeline/s2_handoff.py`), the transit grip regulator (`_onboard_strain_guard`), and both seam trims (`_onboard_ready_trim_step`, `_onboard_counter_backup_step`) consume **only** the 10-dim onboard state vector:
```
s10 = [base_x, base_y + 0.45, sin(yaw), cos(yaw), lift_q, arm_q, grip_l, grip_r, strain_l, strain_r]
```
Simulator flags (`env.retrieved`, `env.mon.held`, `env.placement`, `bottle_pose`, `grip_forces`, `door_qpos`) are never read by policies, handoffs, or control loops.

### Frequency Separation: 4 Hz Semantic VLA + 20 Hz Tactile Impedance
- **4 Hz VLA chunking (`replan = 5` at 20 Hz control):** Fine-tuned 450M SmolVLA (`SigLIP 86.4M` at `0.1×` LR, `SmolVLM2 263.7M` at `0.3×` LR, `Action Expert 99.9M` at `1.0×` LR, `K=4` batched flow matching, `WarmupEMA 0.995`, SDPA) handles visual servoing, global navigation, door articulation, and release timing.
- **20 Hz onboard motor-strain guard:** Reads only finger encoders and motor strain `s10[6:10]` to keep carry grip inside `[5.3, 6.8] N` during high-yaw turns, disengaging permanently once lowered at counter height (`bx > 0.72, arm > 0.20, lift < 0.56`), when the VLA commands release (`bx > 0.55, a[5] > 0.02`), or once `grip_avg > 0.34`.

### `qpos` Storage, Hardware-EGL Rendering & Pixel-Parity Gating
- Datasets are stored as compact physics `qpos` trajectories (`~99 MiB` across 480 episodes instead of `~12 GB` of raw RGB videos) and rendered on-demand via `mujoco.mj_forward` at `~7,100 img/s` across parallel NVIDIA EGL workers (`sim_door/s2_render_door_qpos.py`).
- Splicing `fridge_door_hinge` at `qpos[24] ∈ [84°, 93°]` re-renders doorless `place_counter` trajectories inside `HingedFridgeEnv` with exact geometric consistency.
- Every training pipeline enforces `pipeline/s2_verify_pixel_parity.py` (`mean_abs_diff <= 2.0 / 255` vs live MuJoCo across all 3 cameras; verified `0.000`).

---

## 3. Training & Inference Infrastructure

- **Throughput (`pipeline/s2_train_skill.py`):** Full 450M SmolVLA (`BS = 12 × 3 = 36`, `K = 4` batched flow loss, SDPA, RAM-cached JPEGs) trains at `37–38 samp/s` (`27.7 GB` VRAM on a single 32 GB GPU).
- **Consumer-GPU Evaluation (`--low-vram`):** Swapping inactive 450M skill checkpoints to CPU keeps peak VRAM under `2.8 GB`, enabling full 4-skill closed-loop evaluation and HD multi-camera rendering on an 8 GB laptop GPU.
- **Complete experimental timeline:** See [JOURNAL.md](../JOURNAL.md) for the full chronological record of experiments and diagnostics.
