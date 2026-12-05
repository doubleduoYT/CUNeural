"""Export feed-forward PPO probabilities and verify them in ONNX Runtime."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from stable_baselines3 import PPO


class Policy(torch.nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.policy = agent.policy

    def forward(self, frames):
        return self.policy.get_distribution(frames).distribution.probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.checkpoint.with_suffix(".json").read_text())
    if metadata["model"] not in {"mlp", "cnn"}:
        parser.error("Recurrent ONNX export requires an explicit LSTM state interface.")
    torch.set_num_threads(2)
    model = Policy(PPO.load(args.checkpoint, device="cpu")).eval()
    shape = model.policy.observation_space.shape
    generator = torch.Generator().manual_seed(11)
    frames = torch.randint(256, (2, *shape), dtype=torch.uint8, generator=generator)
    torch.onnx.export(
        model, frames, args.output, opset_version=17, dynamo=False,
        input_names=["frames"], output_names=["probabilities"],
        dynamic_axes={"frames": {0: "batch"}, "probabilities": {0: "batch"}},
    )
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(frames).numpy()
    actual = session.run(["probabilities"], {"frames": frames.numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
