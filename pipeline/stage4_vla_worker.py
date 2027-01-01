#!/usr/bin/env python3
import contextlib
import json
import os
from pathlib import Path
import sys
from importlib.metadata import version

import numpy as np


def serve(checkpoint: Path, assets: Path, observation: Path):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
        if not isinstance(config, SmolVLAConfig):
            raise ValueError("Expected a SmolVLA checkpoint")
        config.vlm_model_name = str(assets)
        config.load_vlm_weights = False
        config.device = "cpu"
        report = json.loads((checkpoint.parent / "report.json").read_text())

        policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True, local_files_only=True)
        policy.to("cuda")
        policy.eval()
        config.device = "cuda"

        pre, post = make_pre_post_processors(
            config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(assets)}},
        )

    zero_noise = os.environ.get("POLICY_ZERO_NOISE", "1") == "1"
    noise_scale = float(os.environ.get("POLICY_NOISE_SCALE", "1.0"))
    cur_instruction = "Put the blue bottle upright on the counter."

    def reply(data):
        print(json.dumps(data, allow_nan=False), file=sys.__stdout__, flush=True)

    reply({
        "ready": True,
        "zero_noise": zero_noise,
        "noise_scale": noise_scale,
        "lerobot": version("lerobot"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "state_dim": report.get("state_dim", 10),
        "action_dim": report.get("action_dim", 6),
    })

    cam_map = report.get(
        "camera_map",
        {
            "observation.images.fridge": "observation.images.camera1",
            "observation.images.overview": "observation.images.camera2",
            "observation.images.wrist": "observation.images.camera3",
        },
    )
    shape = (1, config.chunk_size, config.max_action_dim)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for line in sys.stdin:
            req = json.loads(line)
            if "seed" in req:
                policy.reset()
                torch.manual_seed(int(req["seed"]))
                if "instruction" in req:
                    cur_instruction = str(req["instruction"])
                reply({"reset": True, "instruction": cur_instruction})
                continue
            instr = str(req.get("instruction", cur_instruction))
            with np.load(observation, allow_pickle=False) as data:
                inputs = {
                    "task": [instr],
                    "observation.state": torch.from_numpy(data["state"].astype(np.float32))[None],
                }
                for src_key, tgt_key in cam_map.items():
                    cam = src_key.split(".")[-1]
                    rgb = data[cam]
                    inputs[tgt_key] = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)[None]
            batch = pre(inputs)
            if zero_noise:
                noise = torch.zeros(shape, device="cuda", dtype=torch.float32)
            elif noise_scale != 1.0:
                noise = noise_scale * torch.normal(0.0, 1.0, size=shape, device="cuda", dtype=torch.float32)
            else:
                noise = None
            chunk = post(policy.predict_action_chunk(batch, noise=noise)).float().cpu().numpy()[0]
            steps = int(req.get("steps", 5))
            reply({"actions": chunk[:steps, :6].tolist()})


if __name__ == "__main__":
    serve(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
