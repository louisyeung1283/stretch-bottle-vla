#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import re
from typing import Sequence

VALID_SKILLS = ("open_fridge", "retrieve_bottle", "place_counter", "close_fridge")

SKILL_INSTRUCTIONS = {
    "open_fridge": "Open the fridge door.",
    "retrieve_bottle": "Extract the blue bottle from the fridge and hold it in place.",
    "place_counter": "Carry the blue bottle safely and place it upright on the yellow counter marker.",
    "close_fridge": "Close the fridge door.",
}

SYSTEM2_PROMPT = """Convert the user's robot instruction into a JSON array of ONLY the requested skill(s).
Valid skills: "open_fridge", "retrieve_bottle", "place_counter", "close_fridge".

Examples:
User: "Open the fridge door." -> ["open_fridge"]
User: "Shut the refrigerator." -> ["close_fridge"]
User: "Take the bottle out of the fridge and hold it." -> ["retrieve_bottle"]
User: "Put the blue bottle on the counter." -> ["retrieve_bottle", "place_counter"]
User: "Open the fridge, put the bottle on the counter, and close the fridge." -> ["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"]

Current state: fridge_door_open={door_open}, holding_bottle={holding_bottle}.
User: "{instruction}" ->"""


@dataclass
class SceneState:
    door_open: bool = True
    holding_bottle: bool = False


@dataclass
class PlanResult:
    instruction: str
    raw_skills: list[str]
    validated_skills: list[str]
    repairs: list[str] = field(default_factory=list)
    backend: str = "symbolic"


def validate_and_repair_plan(raw_skills: Sequence[str], state: SceneState) -> tuple[list[str], list[str]]:
    filtered = [s for s in raw_skills if s in VALID_SKILLS]
    repairs: list[str] = []
    if not filtered:
        return [], ["empty_plan"]

    dedup: list[str] = []
    for s in filtered:
        if not dedup or dedup[-1] != s:
            dedup.append(s)

    door_open = bool(state.door_open)
    holding = bool(state.holding_bottle)
    out: list[str] = []

    for skill in dedup:
        if skill == "open_fridge":
            if door_open:
                repairs.append("skip_redundant_open_fridge")
                continue
            out.append("open_fridge")
            door_open = True
        elif skill == "retrieve_bottle":
            if holding:
                repairs.append("skip_already_holding")
                continue
            if not door_open:
                out.append("open_fridge")
                door_open = True
                repairs.append("prepend_open_fridge_for_retrieve")
            out.append("retrieve_bottle")
            holding = True
        elif skill == "place_counter":
            if not holding:
                if not door_open:
                    out.append("open_fridge")
                    door_open = True
                    repairs.append("prepend_open_fridge_for_place")
                out.append("retrieve_bottle")
                holding = True
                repairs.append("prepend_retrieve_bottle_for_place")
            out.append("place_counter")
            holding = False
        elif skill == "close_fridge":
            if not door_open:
                repairs.append("skip_redundant_close_fridge")
                continue
            if holding:
                out.append("place_counter")
                holding = False
                repairs.append("insert_place_counter_before_close")
            out.append("close_fridge")
            door_open = False

    return out, repairs


def parse_instruction_symbolic(instruction: str) -> list[str]:
    text = instruction.lower().strip()
    no_place = bool(re.search(r"\b(without placing|don'?t place|do not place|don'?t put|do not put|just hold|keep holding|hold it)\b", text))

    patterns = {
        "open_fridge": r"\b(open(?:ing)?\s+(?:the\s+)?(?:fridge|refrigerator|door))\b",
        "retrieve_bottle": r"\b(retrieve|fetch|grab|take|pull|pick\s+up|get|extract|remove|lift)\b.*\b(bottle|drink)\b|\b(bottle|drink)\b.*\b(out\s+of|from)\s+(?:the\s+)?(fridge|shelf)\b",
        "place_counter": r"\b(put|place|set|deliver|move|transfer|bring|stand)\b.*\b(counter|table|marker)\b|\b(on(?:to)?\s+(?:the\s+)?(?:yellow\s+)?(?:counter|table|marker))\b",
        "close_fridge": r"\b(close|shut)(?:ing)?\s+(?:the\s+)?(?:fridge|refrigerator|door)\b",
    }

    hits: list[tuple[int, str]] = []
    for skill, pat in patterns.items():
        if skill == "place_counter" and no_place:
            continue
        m = re.search(pat, text)
        if m:
            hits.append((m.start(), skill))

    hits.sort(key=lambda x: x[0])
    skills = [s for _, s in hits]

    if "place_counter" in skills and "retrieve_bottle" not in skills:
        pass
    return skills


def _extract_json_skill_list(text: str) -> list[str]:
    m = re.search(r"\[[^\]]*\]", text, flags=re.DOTALL)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                cleaned = [str(x).strip() for x in arr if str(x).strip() in VALID_SKILLS]
                if cleaned:
                    return cleaned
        except Exception:
            pass
    found = re.findall(r"\b(open_fridge|retrieve_bottle|place_counter|close_fridge)\b", text)
    return list(found)


class System2Planner:

    def __init__(
        self,
        backend: str = "symbolic",
        model_id: str | None = None,
        device: str = "cuda",
    ):
        self.backend = str(backend)
        if model_id is None:
            model_id = (
                "Qwen/Qwen2.5-0.5B-Instruct"
                if self.backend == "llm"
                else "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
            )
        self.model_id = str(model_id)
        self.device = str(device)
        self._processor = None
        self._model = None

    def _lazy_load_llm(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._processor = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_available()) else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype).to(self.device)
        self._model.eval()

    def _lazy_load_vlm(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_available()) else torch.float32
        self._model = AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=dtype).to(self.device)
        self._model.eval()

    def detect_door_open_vlm(self, overview_rgb) -> bool | None:
        import torch
        from PIL import Image

        self._lazy_load_vlm()
        img = Image.fromarray(overview_rgb) if not isinstance(overview_rgb, Image.Image) else overview_rgb
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Look at the white refrigerator on the left. Is its door swung OPEN or CLOSED shut? Answer ONE word: OPEN or CLOSED."},
            ],
        }]
        inputs = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self._model.device)
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, max_new_tokens=6, do_sample=False)
        ans = self._processor.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
        if "OPEN" in ans and "CLOSED" not in ans:
            return True
        if "CLOSED" in ans and "OPEN" not in ans:
            return False
        return None

    def plan(self, instruction: str, state: SceneState, overview_rgb=None, infer_door_from_image: bool = False) -> PlanResult:
        eff_state = SceneState(door_open=state.door_open, holding_bottle=state.holding_bottle)
        if self.backend == "llm":
            import torch

            self._lazy_load_llm()
            messages = [
                {
                    "role": "system",
                    "content": (
                        "Extract ALL requested robot skills in order as a JSON array from: "
                        '["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"]. '
                        "Output ONLY the JSON array. Never omit any action mentioned in the request."
                    ),
                },
                {"role": "user", "content": 'Request: "Open the fridge door."'},
                {"role": "assistant", "content": '["open_fridge"]'},
                {"role": "user", "content": 'Request: "Shut the fridge."'},
                {"role": "assistant", "content": '["close_fridge"]'},
                {"role": "user", "content": 'Request: "Pull out the bottle and hold it without placing it."'},
                {"role": "assistant", "content": '["retrieve_bottle"]'},
                {"role": "user", "content": 'Request: "Put the blue bottle on the counter."'},
                {"role": "assistant", "content": '["retrieve_bottle", "place_counter"]'},
                {"role": "user", "content": 'Request: "Deliver the bottle to the table and shut the fridge."'},
                {"role": "assistant", "content": '["retrieve_bottle", "place_counter", "close_fridge"]'},
                {"role": "user", "content": 'Request: "Open the fridge, grab the bottle, set it on the counter, and close the fridge."'},
                {"role": "assistant", "content": '["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"]'},
                {"role": "user", "content": f'Request: "{instruction}"'},
            ]
            text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._processor([text], return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                out_ids = self._model.generate(**inputs, max_new_tokens=48, do_sample=False)
            gen_txt = self._processor.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            raw = _extract_json_skill_list(gen_txt)
            if not raw:
                raw = parse_instruction_symbolic(instruction)
            validated, repairs = validate_and_repair_plan(raw, eff_state)
            return PlanResult(instruction=instruction, raw_skills=raw, validated_skills=validated, repairs=repairs, backend="llm")

        if self.backend == "vlm":
            import torch
            from PIL import Image

            self._lazy_load_vlm()
            if infer_door_from_image and overview_rgb is not None:
                vis_open = self.detect_door_open_vlm(overview_rgb)
                if vis_open is not None:
                    eff_state.door_open = vis_open

            choice_prompt = (
                "Classify the robot command into ONE letter (A, B, C, D, E, or F):\n"
                "A: Open the fridge door only\n"
                "B: Close the fridge door only\n"
                "C: Take the bottle out of the fridge and hold it (do NOT place on counter)\n"
                "D: Put the bottle from the fridge onto the counter/table\n"
                "E: Put the bottle on the counter AND close the fridge door afterwards\n"
                "F: Open the fridge, put the bottle on the counter, AND close the fridge door\n"
                f'Command: "{instruction}"\n'
                "Letter:"
            )
            content = []
            if overview_rgb is not None:
                img = Image.fromarray(overview_rgb) if not isinstance(overview_rgb, Image.Image) else overview_rgb
                content.append({"type": "image", "image": img})
            content.append({"type": "text", "text": choice_prompt})
            messages = [{"role": "user", "content": content}]
            inputs = self._processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
            ).to(self._model.device)
            with torch.no_grad():
                out_ids = self._model.generate(**inputs, max_new_tokens=4, do_sample=False)
            gen_txt = self._processor.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
            choice_map = {
                "A": ["open_fridge"],
                "B": ["close_fridge"],
                "C": ["retrieve_bottle"],
                "D": ["retrieve_bottle", "place_counter"],
                "E": ["retrieve_bottle", "place_counter", "close_fridge"],
                "F": ["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"],
            }
            m = re.search(r"\b([A-F])\b", gen_txt)
            raw = choice_map[m.group(1)] if m else parse_instruction_symbolic(instruction)
            validated, repairs = validate_and_repair_plan(raw, eff_state)
            return PlanResult(instruction=instruction, raw_skills=raw, validated_skills=validated, repairs=repairs, backend="vlm")

        raw = parse_instruction_symbolic(instruction)
        validated, repairs = validate_and_repair_plan(raw, eff_state)
        return PlanResult(instruction=instruction, raw_skills=raw, validated_skills=validated, repairs=repairs, backend="symbolic")


def run_self_test() -> None:
    planner = System2Planner(backend="symbolic")
    cases = [
        ("Open the fridge door.", SceneState(door_open=False, holding_bottle=False), ["open_fridge"]),
        ("Close the fridge door.", SceneState(door_open=True, holding_bottle=False), ["close_fridge"]),
        ("Shut the refrigerator.", SceneState(door_open=False, holding_bottle=False), []),
        ("Extract the blue bottle from the fridge and hold it in place.", SceneState(door_open=True, holding_bottle=False), ["retrieve_bottle"]),
        ("Extract the blue bottle from the fridge and hold it in place.", SceneState(door_open=False, holding_bottle=False), ["open_fridge", "retrieve_bottle"]),
        ("Put the blue bottle upright on the counter.", SceneState(door_open=True, holding_bottle=False), ["retrieve_bottle", "place_counter"]),
        ("Put the blue bottle upright on the counter.", SceneState(door_open=False, holding_bottle=False), ["open_fridge", "retrieve_bottle", "place_counter"]),
        ("Put the blue bottle upright on the counter.", SceneState(door_open=True, holding_bottle=True), ["place_counter"]),
        ("Open the fridge, grab the blue bottle, put it on the counter, and close the fridge.", SceneState(door_open=False, holding_bottle=False), ["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"]),
        ("Take the bottle from the fridge, set it on the yellow table marker, then shut the fridge door.", SceneState(door_open=True, holding_bottle=False), ["retrieve_bottle", "place_counter", "close_fridge"]),
        ("Gently lift the bottle out of the fridge without placing it.", SceneState(door_open=True, holding_bottle=False), ["retrieve_bottle"]),
        ("Deliver the blue bottle to the counter and close the fridge afterwards.", SceneState(door_open=False, holding_bottle=False), ["open_fridge", "retrieve_bottle", "place_counter", "close_fridge"]),
    ]
    passed = 0
    for instr, st, expected in cases:
        res = planner.plan(instr, st)
        ok = res.validated_skills == expected
        passed += int(ok)
        if not ok:
            print(f"FAIL: {instr!r} state={st} got={res.validated_skills} expected={expected}")
    print(f"System 2 Planner self-test: {passed}/{len(cases)} passed.")
    assert passed == len(cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--backend", choices=("symbolic", "vlm"), default="symbolic")
    p.add_argument("--instruction", type=str, default=None)
    p.add_argument("--door-open", action="store_true")
    p.add_argument("--holding-bottle", action="store_true")
    args = p.parse_args()
    if args.self_test or args.instruction is None:
        run_self_test()
    else:
        pl = System2Planner(backend=args.backend)
        res = pl.plan(args.instruction, SceneState(door_open=args.door_open, holding_bottle=args.holding_bottle))
        print(json.dumps(res.__dict__, indent=2))
