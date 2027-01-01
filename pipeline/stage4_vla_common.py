#!/usr/bin/env python3
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

VLA4_STATE_DIM = 10
VLA4_ACT_DIM = 6
VLA4_CHUNK_SIZE = 50
VLA4_CAMERAS = ("fridge", "overview", "wrist")
VLA4_CAMERA_MAP = {
    "observation.images.fridge": "observation.images.camera1",
    "observation.images.overview": "observation.images.camera2",
    "observation.images.wrist": "observation.images.camera3",
}
JPEG_QUALITY = 90
STRAIN_DEADZONE_RAD = 0.0010

BUCKET_APPROACH = 0
BUCKET_CONTACT = 1
BUCKET_CARRY_PLACE = 2
BUCKET_BIFURCATION = 2
BUCKET_CARRY_LOWER = 3
BUCKET_RELEASE_WITHDRAW = 4

BUCKET_V3_APPROACH = 0
BUCKET_V3_CLOSE = 1
BUCKET_V3_LIFT_EXTRACT = 2
BUCKET_V3_BIFURCATION = 3
BUCKET_V3_CARRY_LOWER = 4
BUCKET_V3_RELEASE_WITHDRAW = 5

APPROACH_PHASES = frozenset({
    "pickup/stow", "pickup/base_align", "pickup/wrist_align", "pickup/pregrasp", "pickup/approach",
})
CONTACT_PHASES = frozenset({
    "pickup/close", "pickup/lift_probe", "pickup/lift", "pickup/extract", "pickup/hold",
})
CARRY_PLACE_PHASES = frozenset({
    "carry_prepare", "turn", "east_aisle", "table_approach", "align", "extend",
    "lower", "release", "withdraw", "settle",
})
RELEASE_WITHDRAW_PHASES = frozenset({"release", "withdraw", "settle"})
FREE_SPACE_CARRY_PHASES = frozenset({"release", "withdraw", "settle"})

STAGE4_GOALS = {
    "retrieve_hold": {
        "train": [
            "Retrieve the blue bottle gently from the fridge and hold it.",
            "Take the bottle out of the fridge and hold it steady.",
            "Pull the blue bottle off the shelf and keep holding it.",
            "Gently lift the bottle out of the fridge without placing it.",
            "Grab the bottle from the fridge and hold it outside.",
            "Remove the bottle from the fridge shelf and stop.",
            "Fetch the blue bottle from inside the fridge and hold.",
        ],
        "eval": [
            "Extract the blue bottle from the fridge and hold it in place.",
            "Carefully pull the bottle out of the fridge and keep it held.",
            "Pick up the bottle from the shelf and hold it clear of the fridge.",
        ],
    },
    "place_counter": {
        "train": [
            "Put the blue bottle upright on the counter.",
            "Pick up the blue bottle from the fridge and place it on the yellow table marker.",
            "Move the bottle from the fridge to the counter.",
            "Take the bottle out of the fridge and set it down on the counter.",
            "Deliver the blue bottle gently to the counter.",
            "Fetch the bottle from the fridge and stand it on the table.",
            "Bring the blue bottle to the counter and release it upright.",
        ],
        "eval": [
            "Grab the blue bottle from the fridge and put it down on the table.",
            "Transfer the bottle from the fridge shelf onto the counter marker.",
            "Retrieve the bottle and place it gently on the counter.",
        ],
    },
}


def vla4_proprio_state(robot) -> np.ndarray:
    pose = robot.base_pose()
    actual = robot.actual_joints()
    grip_tgt = float(robot.targets[5])
    yaw = float(pose[2])
    strain_l = max(0.0, float(actual[5]) - grip_tgt - STRAIN_DEADZONE_RAD) * 500.0
    strain_r = max(0.0, float(actual[6]) - grip_tgt - STRAIN_DEADZONE_RAD) * 500.0
    st = np.array(
        [
            float(pose[0]),
            float(pose[1]) + 0.45,
            float(np.sin(yaw)),
            float(np.cos(yaw)),
            float(actual[0]),
            float(actual[1]),
            float(actual[5]),
            float(actual[6]),
            min(strain_l, 5.0),
            min(strain_r, 5.0),
        ],
        dtype=np.float32,
    )
    assert st.shape == (VLA4_STATE_DIM,) and np.isfinite(st).all(), f"Bad Stage 4 proprio state: {st}"
    return st


def state9_to_state10(state9: np.ndarray) -> np.ndarray:
    s9 = np.asarray(state9, dtype=np.float64)
    assert s9.ndim == 2 and s9.shape[1] == 9
    dyaw = s9[:, 2]
    yaw = dyaw - (np.pi / 2.0)
    s10 = np.column_stack([
        s9[:, 0],
        s9[:, 1],
        np.sin(yaw),
        np.cos(yaw),
        s9[:, 3:9],
    ]).astype(np.float32)
    assert np.isfinite(s10).all()
    return s10


def state26_targets_to_state10(state26: np.ndarray, targets6: np.ndarray) -> np.ndarray:
    st = np.asarray(state26, dtype=np.float64)
    tgt = np.asarray(targets6, dtype=np.float64)
    assert st.ndim == 2 and st.shape[1] == 26
    assert tgt.ndim == 2 and tgt.shape[1] == 6 and len(tgt) == len(st)
    yaw = st[:, 2]
    grip_l = st[:, 11]
    grip_r = st[:, 12]
    grip_tgt = tgt[:, 5]
    strain_l = np.clip(np.maximum(0.0, grip_l - grip_tgt - STRAIN_DEADZONE_RAD) * 500.0, 0.0, 5.0)
    strain_r = np.clip(np.maximum(0.0, grip_r - grip_tgt - STRAIN_DEADZONE_RAD) * 500.0, 0.0, 5.0)
    s10 = np.column_stack([
        st[:, 0],
        st[:, 1] + 0.45,
        np.sin(yaw),
        np.cos(yaw),
        st[:, 6],
        st[:, 7],
        grip_l,
        grip_r,
        strain_l,
        strain_r,
    ]).astype(np.float32)
    assert np.isfinite(s10).all()
    return s10


def phase_names_to_buckets_v2(phases: np.ndarray, goal_id: str = "place_counter") -> tuple[np.ndarray, np.ndarray]:
    n = len(phases)
    ph = [str(x) for x in phases]
    buckets = np.full(n, BUCKET_CARRY_LOWER, dtype=np.uint8)
    contact = np.zeros(n, dtype=np.bool_)

    turn_seen = 0
    for i, p in enumerate(ph):
        if p in APPROACH_PHASES:
            buckets[i] = BUCKET_APPROACH
            contact[i] = False
        elif p in ("pickup/close", "pickup/lift_probe", "pickup/lift", "pickup/extract"):
            buckets[i] = BUCKET_CONTACT
            contact[i] = True
        elif p in ("pickup/hold", "still_hold", "carry_prepare"):
            buckets[i] = BUCKET_BIFURCATION
            contact[i] = True
        elif p == "turn":
            turn_seen += 1
            buckets[i] = BUCKET_BIFURCATION if turn_seen <= 45 else BUCKET_CARRY_LOWER
            contact[i] = True
        elif p in RELEASE_WITHDRAW_PHASES:
            buckets[i] = BUCKET_RELEASE_WITHDRAW
            contact[i] = False
        elif p in CARRY_PLACE_PHASES:
            buckets[i] = BUCKET_CARRY_LOWER
            contact[i] = True
        else:
            raise ValueError(f"Unknown Stage 4 phase name: {p!r}")

    low_idxs = [i for i, p in enumerate(ph) if p == "lower"]
    for i in low_idxs[-25:]:
        buckets[i] = BUCKET_RELEASE_WITHDRAW
    return buckets, contact


def phase_names_to_buckets_v3(phases: np.ndarray, goal_id: str = "place_counter") -> tuple[np.ndarray, np.ndarray]:
    n = len(phases)
    ph = [str(x) for x in phases]
    buckets = np.full(n, BUCKET_V3_CARRY_LOWER, dtype=np.uint8)
    contact = np.zeros(n, dtype=np.bool_)

    cp_seen = 0
    for i, p in enumerate(ph):
        if p in APPROACH_PHASES:
            buckets[i] = BUCKET_V3_APPROACH
            contact[i] = False
        elif p == "pickup/close":
            buckets[i] = BUCKET_V3_CLOSE
            contact[i] = True
        elif p in ("pickup/lift_probe", "pickup/lift", "pickup/extract"):
            buckets[i] = BUCKET_V3_LIFT_EXTRACT
            contact[i] = True
        elif p in ("pickup/hold", "still_hold"):
            buckets[i] = BUCKET_V3_BIFURCATION
            contact[i] = True
        elif p == "carry_prepare":
            cp_seen += 1
            buckets[i] = BUCKET_V3_BIFURCATION if (goal_id == "place_counter" and cp_seen <= 15) else BUCKET_V3_CARRY_LOWER
            contact[i] = True
        elif p in RELEASE_WITHDRAW_PHASES:
            buckets[i] = BUCKET_V3_RELEASE_WITHDRAW
            contact[i] = False
        elif p in CARRY_PLACE_PHASES:
            buckets[i] = BUCKET_V3_CARRY_LOWER
            contact[i] = True
        else:
            raise ValueError(f"Unknown Stage 4 v3 phase name: {p!r}")

    low_idxs = [i for i, p in enumerate(ph) if p == "lower"]
    for i in low_idxs[-25:]:
        buckets[i] = BUCKET_V3_RELEASE_WITHDRAW
    return buckets, contact


def phase_names_to_buckets(phases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(phases)
    buckets = np.full(n, BUCKET_CARRY_PLACE, dtype=np.uint8)
    contact = np.zeros(n, dtype=np.bool_)
    for i, raw_p in enumerate(phases):
        p = str(raw_p)
        if p in APPROACH_PHASES:
            buckets[i] = BUCKET_APPROACH
            contact[i] = False
        elif p in CONTACT_PHASES:
            buckets[i] = BUCKET_CONTACT
            contact[i] = True
        elif p in CARRY_PLACE_PHASES:
            buckets[i] = BUCKET_CARRY_PLACE
            contact[i] = p not in FREE_SPACE_CARRY_PHASES
        else:
            raise ValueError(f"Unknown Stage 1 phase name: {p!r}")
    return buckets, contact


def encode_jpeg_rgb(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def decode_jpeg_rgb(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def jpeg_roundtrip_rgb(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> np.ndarray:
    return decode_jpeg_rgb(encode_jpeg_rgb(rgb, quality=quality))


def save_stage4_episode(
    ep_dir: Path,
    meta: dict,
    states: np.ndarray,
    actions: np.ndarray,
    contact_flags: np.ndarray,
    phase_buckets: np.ndarray,
    cam_jpegs: dict[str, list[bytes]] | None = None,
    cam_src_files: dict[str, Path] | None = None,
    cam_offsets: dict[str, np.ndarray] | None = None,
) -> None:
    import shutil

    ep_dir.mkdir(parents=True, exist_ok=True)
    n = len(states)
    assert states.shape == (n, VLA4_STATE_DIM) and np.isfinite(states).all()
    assert actions.shape == (n, VLA4_ACT_DIM) and np.isfinite(actions).all()
    assert contact_flags.shape == (n,)
    assert phase_buckets.shape == (n,)

    offsets_dict = {}
    if cam_jpegs is not None:
        for cam in VLA4_CAMERAS:
            blobs = cam_jpegs[cam]
            assert len(blobs) == n, f"Camera {cam} len {len(blobs)} != {n}"
            offs = np.zeros(n + 1, dtype=np.int64)
            with (ep_dir / f"cam_{cam}.bin").open("wb") as f:
                cur = 0
                for i, b in enumerate(blobs):
                    f.write(b)
                    cur += len(b)
                    offs[i + 1] = cur
            offsets_dict[f"off_{cam}"] = offs
    elif cam_src_files is not None and cam_offsets is not None:
        for cam in VLA4_CAMERAS:
            shutil.copy2(cam_src_files[cam], ep_dir / f"cam_{cam}.bin")
            offs = np.asarray(cam_offsets[f"off_{cam}"], dtype=np.int64)
            assert len(offs) == n + 1
            offsets_dict[f"off_{cam}"] = offs
    else:
        raise ValueError("Provide either cam_jpegs or (cam_src_files, cam_offsets)")

    np.savez_compressed(
        ep_dir / "traj.npz",
        state=states.astype(np.float32),
        action=actions.astype(np.float32),
        contact=contact_flags.astype(np.bool_),
        phase_bucket=phase_buckets.astype(np.uint8),
        **offsets_dict,
    )
    meta = dict(
        meta,
        schema="stage4_vla_episode_v1",
        frames=int(n),
        state_dim=VLA4_STATE_DIM,
        action_dim=VLA4_ACT_DIM,
        jpeg_quality=JPEG_QUALITY,
    )
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def discover_stage4_episodes(data_dirs: Sequence[Path]) -> list[tuple[int, Path, dict]]:
    found = []
    for src_idx, root in enumerate(data_dirs):
        root = Path(root).resolve()
        if not root.exists():
            continue
        for ep_dir in sorted(root.iterdir()):
            meta_p = ep_dir / "meta.json"
            if not ep_dir.is_dir() or not meta_p.exists():
                continue
            meta = json.loads(meta_p.read_text())
            if meta.get("accepted") and meta.get("frames", 0) > 10:
                if meta.get("goal_id") not in STAGE4_GOALS:
                    raise ValueError(f"Unknown goal_id in {meta_p}: {meta.get('goal_id')}")
                found.append((src_idx, ep_dir, meta))
    return found


def compute_safe_stats_stage4(episodes: list[tuple[int, Path, dict]], train_ep_indices: set[int]) -> dict:
    st_list, ac_list = [], []
    for idx in sorted(train_ep_indices):
        _, ep_dir, _ = episodes[idx]
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z:
            st_list.append(z["state"])
            ac_list.append(z["action"])
    st = np.concatenate(st_list, axis=0).astype(np.float64)
    ac = np.concatenate(ac_list, axis=0).astype(np.float64)
    assert st.shape[1] == VLA4_STATE_DIM and ac.shape[1] == VLA4_ACT_DIM

    st_std = st.std(axis=0)
    ac_std = ac.std(axis=0)
    st_std_safe = np.where(st_std < 0.005, 1.0, np.maximum(st_std, 0.05))
    ac_std_safe = np.where(ac_std < 0.005, 1.0, np.maximum(ac_std, 0.05))

    return {
        "observation.state": {
            "mean": st.mean(axis=0).astype(np.float32),
            "std": st_std_safe.astype(np.float32),
            "min": st.min(axis=0).astype(np.float32),
            "max": st.max(axis=0).astype(np.float32),
        },
        "action": {
            "mean": ac.mean(axis=0).astype(np.float32),
            "std": ac_std_safe.astype(np.float32),
            "min": ac.min(axis=0).astype(np.float32),
            "max": ac.max(axis=0).astype(np.float32),
        },
    }


class Stage4VisualChunkDataset(Dataset):

    def __init__(
        self,
        episodes: list[tuple[int, Path, dict]],
        chunk_size: int = VLA4_CHUNK_SIZE,
        augment: bool = False,
        color_jitter: float = 0.05,
        eval_paraphrase_idx: int = 0,
    ):
        self.episodes = episodes
        self.chunk_size = int(chunk_size)
        self.augment = bool(augment)
        self.color_jitter = float(color_jitter)
        self.eval_paraphrase_idx = int(eval_paraphrase_idx)

        self.ep_arrays: list[dict] = []
        self.index: list[tuple[int, int]] = []
        ep_ids, src_ids, contacts, buckets, shelves, goals, backoffs = [], [], [], [], [], [], []

        for ep_idx, (src_idx, ep_dir, meta) in enumerate(episodes):
            with np.load(ep_dir / "traj.npz", allow_pickle=False) as z:
                arr = {
                    "dir": ep_dir,
                    "state": z["state"].astype(np.float32),
                    "action": z["action"].astype(np.float32),
                    "contact": z["contact"].astype(np.bool_),
                    "phase_bucket": z["phase_bucket"].astype(np.uint8),
                    "goal_id": str(meta["goal_id"]),
                }
                for cam in VLA4_CAMERAS:
                    if f"off_{cam}" in z.files:
                        arr[f"off_{cam}"] = z[f"off_{cam}"].astype(np.int64)
            n = len(arr["state"])
            sh = str(meta.get("case", {}).get("shelf", "all"))
            gid = arr["goal_id"]
            is_bk = bool(meta.get("is_backoff", False))
            self.ep_arrays.append(arr)
            for t in range(n):
                self.index.append((ep_idx, t))
                ep_ids.append(ep_idx)
                src_ids.append(src_idx)
                contacts.append(bool(arr["contact"][t]))
                buckets.append(int(arr["phase_bucket"][t]))
                shelves.append(sh)
                goals.append(gid)
                backoffs.append(is_bk)

        self.ep_ids_arr = np.asarray(ep_ids, dtype=np.int32)
        self.src_ids_arr = np.asarray(src_ids, dtype=np.int32)
        self.contact_arr = np.asarray(contacts, dtype=np.bool_)
        self.bucket_arr = np.asarray(buckets, dtype=np.uint8)
        self.shelves_arr = np.asarray(shelves, dtype=object)
        self.goals_arr = np.asarray(goals, dtype=object)
        self.backoff_arr = np.asarray(backoffs, dtype=np.bool_)

        self._color_tf = None
        if self.augment and self.color_jitter > 0.0:
            from torchvision.transforms import v2
            cj = self.color_jitter
            self._color_tf = v2.ColorJitter(brightness=cj, contrast=cj, saturation=cj, hue=min(0.03, cj * 0.25))

    def __len__(self) -> int:
        return len(self.index)

    def _read_cam_tensor(self, ep_dir: Path, cam: str, offs: np.ndarray, t: int) -> torch.Tensor:
        start = int(offs[t])
        length = int(offs[t + 1] - start)
        with (ep_dir / f"cam_{cam}.bin").open("rb") as f:
            f.seek(start)
            raw = f.read(length)
        rgb = decode_jpeg_rgb(raw).copy()
        img = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        if self._color_tf is not None:
            img = self._color_tf(img)
        return img

    def __getitem__(self, idx: int) -> dict:
        ep_idx, t = self.index[idx]
        arr = self.ep_arrays[ep_idx]
        n = len(arr["state"])
        end = min(n, t + self.chunk_size)
        act_slice = arr["action"][t:end]
        pad_len = self.chunk_size - len(act_slice)
        if pad_len > 0:
            pad_act = np.repeat(act_slice[-1:], pad_len, axis=0)
            chunk = np.concatenate([act_slice, pad_act], axis=0)
            is_pad = np.zeros(self.chunk_size, dtype=np.bool_)
            is_pad[len(act_slice):] = True
        else:
            chunk = act_slice
            is_pad = np.zeros(self.chunk_size, dtype=np.bool_)

        gid = arr["goal_id"]
        if self.augment:
            pool = STAGE4_GOALS[gid]["train"]
            prompt = pool[int(torch.randint(0, len(pool), (1,)).item())]
        else:
            pool = STAGE4_GOALS[gid]["eval"]
            prompt = pool[self.eval_paraphrase_idx % len(pool)]

        item = {
            "task": prompt,
            "goal_id": gid,
            "observation.state": torch.from_numpy(arr["state"][t].copy()),
            "action": torch.from_numpy(chunk.copy()),
            "action_is_pad": torch.from_numpy(is_pad),
            "is_contact": torch.tensor(bool(arr["contact"][t]), dtype=torch.bool),
            "phase_bucket": torch.tensor(int(arr["phase_bucket"][t]), dtype=torch.long),
        }
        for cam in VLA4_CAMERAS:
            tgt = VLA4_CAMERA_MAP[f"observation.images.{cam}"]
            item[tgt] = self._read_cam_tensor(arr["dir"], cam, arr[f"off_{cam}"], t)
        return item


def build_stage4_smolvla(
    base_model: Path,
    processor: Path,
    dataset_stats: dict | None,
    *,
    warmstart_stage3_ckpt: Path | None = None,
    resume_stage4_ckpt: Path | None = None,
    unfreeze_vlm_layers: int = -1,
    unfreeze_vision: bool = True,
    device: str = "cuda",
):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    from safetensors.torch import load_file

    if resume_stage4_ckpt is not None:
        ckpt = Path(resume_stage4_ckpt).resolve()
        cfg = PreTrainedConfig.from_pretrained(ckpt, local_files_only=True)
        cfg.vlm_model_name = str(processor)
        cfg.load_vlm_weights = False
        cfg.device = "cpu"
        cfg.freeze_vision_encoder = not bool(unfreeze_vision)
        cfg.train_expert_only = (unfreeze_vlm_layers == 0 and not unfreeze_vision)
        policy = SmolVLAPolicy.from_pretrained(ckpt, config=cfg, strict=True, local_files_only=True)
        loaded_info = {"resumed_stage4": str(ckpt)}
    else:
        cfg = PreTrainedConfig.from_pretrained(base_model, local_files_only=True)
        cfg.vlm_model_name = str(processor)
        cfg.load_vlm_weights = False
        cfg.device = "cpu"
        cfg.freeze_vision_encoder = not bool(unfreeze_vision)
        cfg.train_expert_only = (unfreeze_vlm_layers == 0 and not unfreeze_vision)
        cfg.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(VLA4_STATE_DIM,)),
            **{tgt: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320)) for tgt in VLA4_CAMERA_MAP.values()},
        }
        cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(VLA4_ACT_DIM,))}
        policy = SmolVLAPolicy.from_pretrained(base_model, config=cfg, local_files_only=True)
        loaded_info = {"base_model": str(base_model), "warmstart_stage3_loaded": 0, "warmstart_skipped": []}

        if warmstart_stage3_ckpt is not None:
            ws = Path(warmstart_stage3_ckpt).resolve()
            if (ws / "pretrained_model").is_dir():
                ws = ws / "pretrained_model"
            sd_s3 = load_file(str(ws / "model.safetensors"))
            cur = policy.state_dict()
            n_loaded = 0
            skipped = []
            with torch.no_grad():
                for k, v in sd_s3.items():
                    if "state_proj" in k:
                        skipped.append(k)
                        continue
                    if k in cur and cur[k].shape == v.shape:
                        cur[k].copy_(v)
                        n_loaded += 1
                    else:
                        skipped.append(k)
            loaded_info["warmstart_stage3_ckpt"] = str(ws)
            loaded_info["warmstart_stage3_loaded"] = n_loaded
            loaded_info["warmstart_stage3_total"] = len(sd_s3)
            loaded_info["warmstart_skipped"] = skipped

    vlm = policy.model.vlm_with_expert.vlm
    for p in policy.parameters():
        p.requires_grad_(True)
    for name, p in vlm.named_parameters():
        if "vision_model" in name:
            p.requires_grad_(bool(unfreeze_vision))
        elif "connector" in name:
            p.requires_grad_(bool(unfreeze_vision or unfreeze_vlm_layers != 0))
        elif unfreeze_vlm_layers == 0:
            p.requires_grad_(False)
        elif unfreeze_vlm_layers > 0:
            keep = False
            if "text_model.layers." in name:
                try:
                    layer_idx = int(name.split("text_model.layers.")[1].split(".")[0])
                    if layer_idx >= 16 - unfreeze_vlm_layers:
                        keep = True
                except Exception:
                    keep = False
            elif "text_model.norm" in name:
                keep = True
            p.requires_grad_(keep)
        else:
            p.requires_grad_(True)

    if unfreeze_vlm_layers == 0 and not unfreeze_vision:
        vlm.to(torch.bfloat16)

    policy.to(device).train()
    cfg.device = device
    if resume_stage4_ckpt is not None:
        pre, post = make_pre_post_processors(
            cfg,
            pretrained_path=str(Path(resume_stage4_ckpt).resolve()),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(processor)}},
        )
        loaded_info["normalizer"] = "immutable_from_resume_ckpt"
    else:
        assert dataset_stats is not None
        pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=dataset_stats)
        loaded_info["normalizer"] = "fresh_from_train_stats"
    return policy, pre, post, cfg, loaded_info
