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

VLA_STATE_DIM = 9
VLA_ACT_DIM = 6
VLA_CHUNK_SIZE = 50
VLA_CAMERAS = ("fridge", "overview", "wrist")
VLA_CAMERA_MAP = {
    "observation.images.fridge": "observation.images.camera1",
    "observation.images.overview": "observation.images.camera2",
    "observation.images.wrist": "observation.images.camera3",
}
VLA_INSTRUCTION = "Retrieve the blue bottle gently from the fridge."
JPEG_QUALITY = 90
STRAIN_DEADZONE_RAD = 0.0010


def vla_proprio_state(robot) -> np.ndarray:
    pose = robot.base_pose()
    actual = robot.actual_joints()
    grip_tgt = float(robot.targets[5])
    dyaw = float(np.arctan2(np.sin(pose[2] + np.pi / 2.0), np.cos(pose[2] + np.pi / 2.0)))
    strain_l = max(0.0, float(actual[5]) - grip_tgt - STRAIN_DEADZONE_RAD) * 500.0
    strain_r = max(0.0, float(actual[6]) - grip_tgt - STRAIN_DEADZONE_RAD) * 500.0
    st = np.array(
        [
            float(pose[0]),
            float(pose[1]) + 0.45,
            dyaw,
            float(actual[0]),
            float(actual[1]),
            float(actual[5]),
            float(actual[6]),
            min(strain_l, 5.0),
            min(strain_r, 5.0),
        ],
        dtype=np.float32,
    )
    assert st.shape == (VLA_STATE_DIM,) and np.isfinite(st).all(), f"Bad VLA proprio state: {st}"
    return st


def encode_jpeg_rgb(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def decode_jpeg_rgb(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def jpeg_roundtrip_rgb(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> np.ndarray:
    return decode_jpeg_rgb(encode_jpeg_rgb(rgb, quality=quality))


def save_visual_episode(
    ep_dir: Path,
    meta: dict,
    states: np.ndarray,
    actions: np.ndarray,
    contact_flags: np.ndarray,
    cam_jpegs: dict[str, list[bytes]],
) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    n = len(states)
    assert states.shape == (n, VLA_STATE_DIM)
    assert actions.shape == (n, VLA_ACT_DIM)
    assert contact_flags.shape == (n,)

    offsets_dict = {}
    for cam in VLA_CAMERAS:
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

    np.savez_compressed(
        ep_dir / "traj.npz",
        state=states.astype(np.float32),
        action=actions.astype(np.float32),
        contact=contact_flags.astype(np.bool_),
        **offsets_dict,
    )
    meta = dict(meta, frames=int(n), state_dim=VLA_STATE_DIM, action_dim=VLA_ACT_DIM, jpeg_quality=JPEG_QUALITY)
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def discover_episodes(data_dirs: Sequence[Path]) -> list[tuple[int, Path, dict]]:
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
                found.append((src_idx, ep_dir, meta))
    return found


def compute_safe_stats(episodes: list[tuple[int, Path, dict]], train_ep_indices: set[int]) -> dict:
    st_list, ac_list = [], []
    for idx in sorted(train_ep_indices):
        _, ep_dir, _ = episodes[idx]
        with np.load(ep_dir / "traj.npz", allow_pickle=False) as z:
            st_list.append(z["state"])
            ac_list.append(z["action"])
    st = np.concatenate(st_list, axis=0).astype(np.float64)
    ac = np.concatenate(ac_list, axis=0).astype(np.float64)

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


class FastVisualChunkDataset(Dataset):

    def __init__(
        self,
        episodes: list[tuple[int, Path, dict]],
        chunk_size: int = VLA_CHUNK_SIZE,
        augment: bool = False,
        color_jitter: float = 0.15,
    ):
        self.episodes = episodes
        self.chunk_size = int(chunk_size)
        self.augment = bool(augment)
        self.color_jitter = float(color_jitter)
        self.ep_arrays: list[dict] = []
        self.index: list[tuple[int, int]] = []
        self.ep_ids_per_sample: list[int] = []
        self.src_ids_per_sample: list[int] = []
        self.contact_per_sample: list[bool] = []
        self.shelf_per_sample: list[str] = []

        for ep_idx, (src_idx, ep_dir, meta) in enumerate(episodes):
            with np.load(ep_dir / "traj.npz", allow_pickle=False) as z:
                arr = {
                    "dir": ep_dir,
                    "state": z["state"].astype(np.float32),
                    "action": z["action"].astype(np.float32),
                    "contact": z["contact"].astype(np.bool_),
                }
                for cam in VLA_CAMERAS:
                    arr[f"off_{cam}"] = z[f"off_{cam}"].astype(np.int64)
            n = len(arr["state"])
            sh = str(meta.get("case", {}).get("shelf", "all"))
            self.ep_arrays.append(arr)
            for t in range(n):
                self.index.append((ep_idx, t))
                self.ep_ids_per_sample.append(ep_idx)
                self.src_ids_per_sample.append(src_idx)
                self.contact_per_sample.append(bool(arr["contact"][t]))
                self.shelf_per_sample.append(sh)

        self.ep_ids_arr = np.asarray(self.ep_ids_per_sample, dtype=np.int32)
        self.src_ids_arr = np.asarray(self.src_ids_per_sample, dtype=np.int32)
        self.contact_arr = np.asarray(self.contact_per_sample, dtype=np.bool_)
        self.shelves_arr = np.asarray(self.shelf_per_sample, dtype=object)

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

        item = {
            "observation.state": torch.from_numpy(arr["state"][t].copy()),
            "action": torch.from_numpy(chunk.copy()),
            "action_is_pad": torch.from_numpy(is_pad),
            "is_contact": torch.tensor(bool(arr["contact"][t]), dtype=torch.bool),
        }
        for cam in VLA_CAMERAS:
            tgt = VLA_CAMERA_MAP[f"observation.images.{cam}"]
            item[tgt] = self._read_cam_tensor(arr["dir"], cam, arr[f"off_{cam}"], t)
        return item


def build_stage3_smolvla(
    base_model: Path,
    processor: Path,
    dataset_stats: dict,
    *,
    stage1_vlm_ckpt: Path | None = None,
    resume_stage3_ckpt: Path | None = None,
    unfreeze_vlm_layers: int = 0,
    unfreeze_vision: bool = False,
    device: str = "cuda",
):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    from safetensors.torch import load_file

    if resume_stage3_ckpt is not None:
        ckpt = Path(resume_stage3_ckpt).resolve()
        cfg = PreTrainedConfig.from_pretrained(ckpt, local_files_only=True)
        cfg.vlm_model_name = str(processor)
        cfg.load_vlm_weights = False
        cfg.device = "cpu"
        cfg.freeze_vision_encoder = not bool(unfreeze_vision)
        cfg.train_expert_only = (unfreeze_vlm_layers == 0 and not unfreeze_vision)
        policy = SmolVLAPolicy.from_pretrained(ckpt, config=cfg, strict=True, local_files_only=True)
        loaded_info = {"resumed_stage3": str(ckpt)}
    else:
        cfg = PreTrainedConfig.from_pretrained(base_model, local_files_only=True)
        cfg.vlm_model_name = str(processor)
        cfg.load_vlm_weights = False
        cfg.device = "cpu"
        cfg.freeze_vision_encoder = not bool(unfreeze_vision)
        cfg.train_expert_only = (unfreeze_vlm_layers == 0 and not unfreeze_vision)
        cfg.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(VLA_STATE_DIM,)),
            **{tgt: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 240, 320)) for tgt in VLA_CAMERA_MAP.values()},
        }
        cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(VLA_ACT_DIM,))}
        policy = SmolVLAPolicy.from_pretrained(base_model, config=cfg, local_files_only=True)
        loaded_info = {"base_model": str(base_model), "stage1_tensors_loaded": 0}

        if stage1_vlm_ckpt is not None and Path(stage1_vlm_ckpt).exists():
            sd_s1 = load_file(str(Path(stage1_vlm_ckpt) / "model.safetensors"))
            cur = policy.state_dict()
            n_loaded = 0
            for k, v in sd_s1.items():
                if k in cur and cur[k].shape == v.shape and "state_proj" not in k and "action_" not in k:
                    cur[k].copy_(v)
                    n_loaded += 1
            loaded_info["stage1_vlm_ckpt"] = str(stage1_vlm_ckpt)
            loaded_info["stage1_tensors_loaded"] = n_loaded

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
    if resume_stage3_ckpt is not None:
        pre, post = make_pre_post_processors(
            cfg,
            pretrained_path=str(Path(resume_stage3_ckpt).resolve()),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(processor)}},
        )
        loaded_info["normalizer"] = "immutable_from_resume_ckpt"
    else:
        pre, post = make_smolvla_pre_post_processors(cfg, dataset_stats=dataset_stats)
        loaded_info["normalizer"] = "fresh_from_train_stats"
    return policy, pre, post, cfg, loaded_info
