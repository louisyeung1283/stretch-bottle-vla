# Engineering Journal

An empirical record of hypotheses, alternatives considered, negative results, and design decisions across the project. Every reported metric uses exact denominators under unmodified MuJoCo simulator contracts.

---

## 1. Baseline Forensics & Gripper Geometry

Before training new policies, we audited prior runs and the Stretch 4 fridge scene to understand why earlier pure-BC models failed to retrieve bottles reliably.

- **Aperture bottleneck:** Measuring fingertip collision gaps across targets showed `0.30` left only `70.3 mm` clearance for `50–70 mm` bottles (causing edge collisions), while `0.45` self-clipped (`0.0 mm`). Opening to **`0.40` (`106.5 mm`)** with varied pregrasp standoffs (`[0.045, 0.105] m`) gave **`9/9` full-task teacher success** across all three shelves with `0.00 Ns` fixture contact and `7.90 N` median peak force.
- **Stage 1 BC failure (`0.00758` val loss → `0/30` closed-loop):** Fine-tuning an unfrozen-VLM SmolVLA (`316.3M` trainable params, `K=4` multi-sample flow matching, `EMA 0.995`) on 250 wide-aperture demonstrations (`526,694` frames) achieved **`MAE@10 = 0.0031`** open-loop on held-out episodes, yet froze on `30/30` closed-loop rollouts.
- **Root cause:** In all 250 demos, wrist actions `act[5:8]` were identically zero, leaving wrist velocity/position state channels with `std = 8e-5` to `1.7e-4`. Tiny step-0 flow noise (`~0.006`) moved the wrist by `0.08°`, producing a `+9σ` to `+24σ` OOD state spike that collapsed lift actions to zero. Masking `act[5:8] = 0` at inference immediately unfroze reaching and grasping without retraining, confirming the mechanism—while exposing compounding base-alignment drift and `<= 8.0 N` force control as structural bottlenecks of open-loop BC.

---

## 2. State-Space RL Teacher: Causal Confusion & Contact-Phase Residual PPO

To produce a policy capable of recovering from contact drift under the `<= 8.0 N` gentle-retrieval contract, we built a 6-DOF MuJoCo RL environment (`pipeline/stage2_rl_env.py`, 36 bounded obs, zero passive wrist channels) and tested three approaches.

| Alternative Considered | Result (Held-Out) | Why Adopted or Rejected |
|---|---|---|
| **RLPD / Off-policy SAC** (`gamma=0.99`, then `0.997`) | `0/10` (`5/10` grasp) → collapsed to hovering / `0/20` | Two fatal issues: `-20` drop penalty cliff made hovering safer than grasping, and 1-step TD(0) over a `333`-step (`gamma=0.997`) 20 Hz horizon overestimated Q-values (`67.2` vs `53.7` physical ceiling). |
| **Full-episode BC → PPO** | `10/20` (50%) | Peaked early (`62.7k`) then drifted from unanchored on-policy shift (`n_steps=512`). |
| **Contact-Phase Residual PPO around Causal-Fix BC** | **`57/60` (95.0%)** (`dev 30/30`, `unseen 27/30`) | **Adopted.** Eliminated free-space random-walk drift, focused exploration exclusively on contact/lift/extract, and matched the privileged scripted oracle (`57/60 = 95.0%`). |

### Key Empirical Findings
1. **Causal confusion in 20 Hz BC:** Unmasked BC reached `0.0064` val MAE yet scored **`0/10` grasps** closed-loop because the MLP copied its own previous action via `base_vel`, `joint_vel`, `targets`, and `defl` (de Haan et al., NeurIPS 2019). Controlled ablation proved masking all 11 action-echo channels + clamping near-constant `fix_f` channels jumped pure BC from `0/10` to **`10/10` grasp, `5/10` retrieval** (`41/60 = 68.3%` across 3 shelves).
2. **20 Hz cannot be downsampled to 10 Hz:** Stretch 4's compliant finger stiffness is `2,393 N/rad`; at 10 Hz a single step swings `12.0 N` and fails `0/10` demo replay. Keeping 20 Hz control while raising `gamma: 0.99 → 0.997` solved credit assignment without breaking contact physics.
3. **Contact-phase residual PPO + `+58 mm` overhang lift:** Freezing the causal-fix BC backbone and training a bounded residual policy only during contact (`pipeline/stage2_residual_rl.py`) reached **`30/30` (100%)** on `dev30` and **`57/60` (95.0%)** across `dev30 + unseen30` (`60/60` grasp, `7.60 N` median peak force, `0.005 Ns` fixture impulse), solving all `3/3` cases where the scripted oracle failed. Adding a `+58 mm` smooth climb once clear of the shelf overhang gave `+28 mm` vertical safety margin over the `30 mm` retrieval threshold for downstream VLA distillation.

---

## 3. RL-to-VLA Distillation: `1/15 → 7/15 → 53/60 (88.3%)` Pure-Vision Retrieval

Distilling the privileged RL teacher into a pure-vision 450M SmolVLA (`3× RGB` + onboard `s10`, zero bottle coordinates) surfaced three subtle engineering failure modes that offline validation loss never showed:

1. **11× lift dynamic-range collapse (`vla_r1`):** On `dev15`, `vla_r1` grasped and pulled bottles completely out of the fridge at `4.5–6.9 N` (`0.0 Ns` fixture) yet missed `mon.success` by only **`4–7 mm`** of vertical clearance (`+23..26 mm` vs `+30 mm`). Free-space lift transit (`std = 0.658`) swamped contact extraction (`std = 0.060`), causing a `-13.2%` under-lift bias. Adding contact-phase loss weighting (`--contact-lift-weight 6.0`, `--contact-grip-weight 2.0`) produced the first verified pure-vision retrieval (`1/15`).
2. **`bf16` weight truncation at inference (7× jump with zero retraining):** Auditing `stage3_vla_worker.py` revealed it cast policy weights directly to `bfloat16` at eval time instead of keeping `fp32` master weights under `torch.autocast("cuda", dtype=torch.bfloat16)` as in training. Fixing that single mismatch immediately jumped the exact same checkpoint from `1/15 (6.7%)` to **`7/15 (46.7%)`** with `0/15` drops.
3. **Full-450M unfreezing (`SigLIP + VLM + Action Expert`):** Unfreezing the `86.4M` SigLIP vision encoder (`0.1×` LR) alongside SmolVLM2 (`0.3×` LR) and Action Expert (`1.0×` LR), using `fp32` eval weights, PyTorch SDPA, balanced per-shelf sampling, and `+58 mm` teacher demos (`data_r0_v2`, 180 episodes) yielded **`14/15 (93.3%)`** on `dev15` and **`53/60 (88.3%)`** across the full 60-case benchmark (`60/60` grasps, `0.000 Ns` max fixture impulse across all 60 episodes; `26/30 = 86.7%` on strictly untouched `unseen30`).
4. **Blind-camera ablation:** Zeroing RGB inputs on `e000–e004` dropped retrieval from **`5/5 (100%)`** to **`0/5 (0.00 N)`**, confirming genuine closed-loop visual servoing.

---

## 4. Monolithic Full-Task Ceiling & the Bimodal Data Trap

Extending from retrieval to full fetch-and-place (`retrieve_bottle → carry → place_counter`) exposed why monolithic long-horizon BC hits a sharp scaling wall:

- **Monolithic `M1-R0` (15k EMA, RL-compressed teacher):** Achieved **`14/15` (93.3%)** on `retrieve_hold` and **`12/15` (80.0%)** retrieval in full-task rollouts, but only **`5/15` (33.3%)** full-task placement due to phase dilution across 1,200-step multi-stage trajectories.
- **Controlled negative result — Bimodal DAgger (`M1-R1`):** Mixing 55% old low-clearance demos (`+4.5 cm` carry height) with 45% high-margin recovery demos (`+11 cm`) collapsed closed-loop full-task success from `33.3%` down to **`1/12` (8.3%)** and degraded retrieval (`58.3%`). Flow-matching velocity fields averaged between two incompatible trajectory manifolds.
- **Architectural pivot:** Rather than continuing to force a single monolithic policy to learn four distinct contact-rich phases (door opening, gentle shelf extraction, counter placement, door closing), we adopted a **System 2 + System 1 hierarchy**: a lightweight language planner + deterministic precondition guard routing to **dedicated single-manifold 450M SmolVLA skill policies**, linked by **100% onboard `s10`-only completion detectors**.

---

## 5. Dedicated `place_counter` Skill: `13.3% → 73.3%` (`S1 → S2`)

| Iteration | Dataset & Control Configuration | `dev15` `S1 → S2` Success | Failure Diagnosis |
|---|---|---:|---|
| **Skill 2 v1** (8k EMA) | Randomized `pext ∈ [0.24, 0.34]`, `0.40` release, `-0.11 m` retract, raw 4 Hz grip | `2/15` (13.3%) | Base-vs-arm ambiguity (`arm` drifted OOD to `0.433`); narrow `0.40` release hooked bottles on retract; 4 Hz grip decayed during 90° turns. |
| **Skill 2 v2** (9.5k EMA) | Locked canonical `pext = 0.28`, wide `0.495` release, `-0.16 m` retract, `120` Skill-1-matched + `60` mid-recovery + `60` counter-recovery demos, 20 Hz onboard `s10` strain guard | **`11/15` (73.3%)** (**Middle `5/5 = 100%`**, Lower `3/5`, Upper `3/5`) | **+60.0 pts (5.5×) over v1; +40.0 pts over monolithic `M1-R0`.** `15/15 (100%)` onboard handoff TP (`0` FP, `0` misses); `0.000 Ns` fixture on all 11 wins. |

Separating **4 Hz semantic VLA planning** (navigation, alignment, release timing) from a **20 Hz onboard motor-strain transit regulator** (reading only `s10[6:10]` finger deflection/strain, zero simulator flags) eliminated mid-turn slip drops while preserving clean autonomous counter release.

---

## 6. Articulated Hinged Fridge Door & Pixel-Parity Forensics (`0/9 → 30/30`)

To add `open_fridge` and `close_fridge` without editing any protected simulator files, we built a non-destructive `MjSpec` wrapper (`sim_door/hinged_fridge.py`, `door_env.py`) adding a physically hinged glass door (`[0°, 95°]`) with spring-damper resistance and handle collision geometry.

- **Silent renderer bug (`Door v1: 0/9`):** To avoid shipping gigabytes of video, we compressed 240 door episodes to `31 MiB` of physics `qpos` trajectories and rendered them on GPU EGL. Door v1 converged cleanly offline (`val_mae10 = 0.0117`) yet scored **`0/9` (0%)** closed-loop. Forensic frame comparison revealed the renderer called `mujoco.mj_kinematics` instead of `mujoco.mj_forward`, skipping `mj_camlight` and leaving moving `fridge` and `wrist` cameras stuck at `(0,0,0)` (`mean_abs_diff = 126–200 / 255`).
- **Permanent safeguard (`pipeline/s2_verify_pixel_parity.py`):** Switching to `mj_forward` and enforcing a mandatory pre-training parity gate (`mean_abs_diff <= 2.0 / 255` against live MuJoCo across all 3 cameras; verified **`0.000`** across all checked frames) turned Door v2 into **`30/30` (100.0%)** on `dev15` (`15/15` `open_fridge` at `82.3°–92.8°`, `15/15` `close_fridge` at `-0.0°`, `0.0°` bottle tilt on all 30 rollouts) on unseen language paraphrases.

---

## 7. Closing the Full 4-Skill Chain (`0/15 → 2/15 ALL4`)

Chaining all four skills zero-shot from one natural-language instruction (`"Open the fridge, put the blue bottle upright on the counter, and close the fridge door."`) initially scored **`0/15` (`open 15/15`, `ret 2/15`)**, exposing four exact cross-boundary seams:

1. **Post-`open_fridge` parking drift:** `M1-R0` was trained only from one fixed spawn `[0.087, -0.433, -pi/2]`, so even `2 cm / 2°` parking variance caused crooked grasps. Adding a pure wheel-odometry/encoder docking trim (`_onboard_ready_trim_step`, `s10[0:8]` only) immediately restored **`7/8` (87.5%)** retrieval whenever `open_fridge` parked cleanly.
2. **Open-door visual shift in `s2_place`:** With the articulated door resting open at `~89°` inside `overview`, doorless `s2_place v2` dropped sharply. Splicing `fridge_door_hinge` at `qpos[24] ∈ [84°, 93°]` (`sim_door/s2_render_door_qpos.py`, verified `abs_diff = 0.000`) and running 2,000 hinged-door adaptation steps (`val_mae10 = 0.00573`) + 3,100 Door B2 polish steps (`42%` `open_pull_park` sampling, `val_mae10 = 0.00990`) bridged the visual gap.
3. **Counter-release deadlock in `_onboard_strain_guard`:** Forensics on `e006`, `e010`, and `e012` showed `Place Hinged` delivered bottles upright (`0.3°–1.1°`) within `4.6–5.5 cm` of target center, then commanded a gentle release below the guard's `0.08` threshold—causing the guard to zero `a[5]` and push the lift into the counter until base-tilt abort. Disengaging the guard once lowered at counter height (`bx > 0.72, arm > 0.20, lift < 0.56` or `a[5] > 0.02`, purely `s10`) immediately turned those episodes into `4.1–10.2 mm` center-offset upright placements.
4. **Post-placement arm clearance:** Adding an onboard arm-stow + `18 cm` straight backup (`_onboard_counter_backup_step`, `s10[0], s10[5]` only) prevented `close_fridge` from clipping the placed bottle on departure.

### Final Polished 4-Skill Chain (`dev15`, Unmodified Contracts, Zero Cheats)
- **`open_fridge`:** **`15/15` (100.0%)** opened `>= 82°` (`8/15` parked cleanly at `87.8°–90.7°`; `7/15` clipped/stalled on return from the tight `y = -0.433` chain spawn).
- **`retrieve_bottle`:** **`7/15` (46.7%)** overall (**`7/8 = 87.5%`** conditional on clean parking).
- **`place_counter`:** **`3/15` (20.0%)** strict contract pass (**`3/7 = 42.9%`** conditional on retrieval; `e010_middle_50mm` placed upright `0.001°` at `13.4 mm` offset, timing out `2.3 cm` shy of clearance).
- **Full 4-Skill Chain (`ALL4 = 1`):** **`2/15` (13.3%)** (`e000_lower_69mm` in `2,654` steps and `e012_lower_52mm` in `2,605` steps, plus `e006` stopping `close_fridge` at `5.8°` vs `4.0°`), proving end-to-end pure-vision 4-skill execution across both large (`69 mm`) and small (`52 mm`) bottles and isolating the exact remaining bottleneck for future work: fine-tuning `M1-R0` with open-door visuals and `±15 cm` start-pose randomization, plus adding tight-start door-return recoveries.
