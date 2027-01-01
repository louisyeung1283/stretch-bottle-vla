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
        policy.to("cuda", dtype=torch.bfloat16)
        policy.eval()
        config.device = "cuda"

        pre, post = make_pre_post_processors(
            config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": str(assets)}},
        )

    crf = os.environ.get("POLICY_IMAGE_CRF")
    zero_noise = os.environ.get("POLICY_ZERO_NOISE") == "1"
    noise_scale = float(os.environ.get("POLICY_NOISE_SCALE", "1"))
    if not 0 <= noise_scale <= 1 or (zero_noise and noise_scale != 1):
        raise ValueError("Invalid POLICY_ZERO_NOISE / POLICY_NOISE_SCALE combination")

    def h264(rgb):
        import av
        from fractions import Fraction
        enc = av.CodecContext.create("libx264", "w")
        enc.width, enc.height, enc.pix_fmt, enc.time_base = rgb.shape[1], rgb.shape[0], "yuv420p", Fraction(1, 20)
        enc.options = {"crf": crf}
        packets = list(enc.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")))
        packets += list(enc.encode(None))
        dec = av.CodecContext.create("h264", "r")
        frames = [f for p in packets for f in dec.decode(p)] + list(dec.decode(None))
        return frames[0].to_ndarray(format="rgb24")

    def reply(data):
        print(json.dumps(data, allow_nan=False), file=sys.__stdout__, flush=True)

    reply({
        "ready": True,
        "image_crf": crf,
        "zero_noise": zero_noise,
        "noise_scale": noise_scale,
        "lerobot": version("lerobot"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
        "n_action_steps": config.n_action_steps,
    })

    shape = (1, config.chunk_size, config.max_action_dim)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for line in sys.stdin:
            req = json.loads(line)
            if "seed" in req:
                policy.reset()
                torch.manual_seed(int(req["seed"]))
                reply({"reset": True})
                continue
            with np.load(observation, allow_pickle=False) as data:
                inputs = {"task": [report["instruction"]], "observation.state": torch.from_numpy(data["state"])[None]}
                for src_key, tgt_key in report["camera_map"].items():
                    cam = src_key.split(".")[-1]
                    rgb = h264(data[cam]) if crf else data[cam]
                    inputs[tgt_key] = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)[None]
            batch = pre(inputs)
            if zero_noise:
                noise = torch.zeros(shape, device="cuda", dtype=torch.float32)
            elif noise_scale != 1.0:
                noise = noise_scale * torch.normal(0.0, 1.0, size=shape, device="cuda", dtype=torch.float32)
            else:
                noise = None
            chunk = post(policy.predict_action_chunk(batch, noise=noise)).float().cpu().numpy()[0]
            steps = int(req.get("steps", 10))
            reply({"actions": chunk[:steps].tolist()})


if __name__ == "__main__":
    serve(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
