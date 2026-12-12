"""Generate 48 kHz FP32 reference files for MossFormer2WaveformTests.

Provide a ClearerVoice-Studio checkout, the original last_best_checkpoint.pt,
mono 48 kHz audio (PCM16 WAV or raw little-endian float32), and an output directory.
ClearerVoice's decode_one_audio and torchaudio's fbank run unchanged.
"""

import argparse
import sys
import types
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio
import yaml

LENGTHS = (
    192000, 192001, 192192, 192383, 475200, 480000, 960000, 960001,
    984000, 1044000, 1056000, 1200000, 1440000, 5760000,
)
SEED = 1


def load_model(package_dir, checkpoint):
    # Import the model directly, without starting ClearVoice's CLI.
    package = types.ModuleType("clearvoice")
    package.__path__ = [str(package_dir)]
    sys.modules["clearvoice"] = package
    from clearvoice.models.mossformer2_se.mossformer2_se_wrapper import MossFormer2_SE_48K
    from clearvoice.utils.decode import decode_one_audio

    config = package_dir / "config/inference/MossFormer2_SE_48K.yaml"
    args = argparse.Namespace(**yaml.safe_load(config.read_text()))
    args.use_cuda = 0
    model = MossFormer2_SE_48K(args).model
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = data.get("model", data)
    # Accept DataParallel checkpoints. Require every tensor the model uses.
    by_name = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict({key: by_name[key.removeprefix("module.")] for key in model.state_dict()})
    return model.eval(), args, decode_one_audio


def write_noise(out):
    # Independently reproduce the CPU randn draws Kaldi consumes, including
    # a fresh draw for every overlapping sample. No generator in the model
    # or in torchaudio is replaced.
    sizes = {1 + (n - 1920) // 384 for n in LENGTHS if n <= 960000}
    for frames in sorted(sizes):
        rng = torch.Generator().manual_seed(SEED)
        for i in range(40 if frames == 496 else 1):
            draws = torch.randn((frames, 1920), generator=rng)
            draws.numpy().tofile(out / f"noise-{frames}-{i}.f32")


def decode_with_stages(model, decode, args, audio, out):
    # Observe the first pass without replacing any features or model output.
    def record(module, inputs, outputs):
        inputs[0].detach().cpu().numpy().tofile(out / "features.f32")
        outputs[-1].detach().cpu().numpy().tofile(out / "mask.f32")

    with model.register_forward_hook(record):
        return decode(model, torch.device("cpu"), audio[None], args)


def write_padded_case(model, decode, args, out):
    # At 30 s the window starting at 27 s has 3 s of loud audio then
    # 1 s of decoder padding. Observe the first dither-only frame.
    audio = np.random.default_rng(42).uniform(-0.8, 0.8, 30 * 48000).astype("<f4")
    audio.tofile(out / "loud.f32")
    rows = []

    def record(module, inputs, outputs):
        rows.append(inputs[0][0, 375, :60].detach().cpu().numpy().copy())

    torch.manual_seed(SEED)
    with model.register_forward_hook(record):
        output = decode(model, torch.device("cpu"), audio[None], args)
    rows[9].tofile(out / "padded-banks.f32")
    np.asarray(output, dtype="<f4")[:audio.size].tofile(out / "loud.pt")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "checkpoint", "input", "out"):
        parser.add_argument(name, type=Path)
    options = parser.parse_args()
    torch.set_num_threads(4)
    print(f"torch {torch.__version__}, torchaudio {torchaudio.__version__}, CPU, seed {SEED}")
    model, args, decode = load_model(options.checkout / "clearvoice/clearvoice", options.checkpoint)
    if options.input.suffix.lower() == ".wav":
        with wave.open(str(options.input)) as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (48000, 1, 2):
                parser.error("Expected a mono 48 kHz PCM16 WAV")
            x = np.frombuffer(source.readframes(max(LENGTHS)), dtype="<i2").astype(np.float32) / 32768.0
    else:
        x = np.fromfile(options.input, dtype="<f4", count=max(LENGTHS))
    if x.size == 0 or not np.isfinite(x).all():
        parser.error("Provide finite audio samples")
    x = np.resize(x, max(LENGTHS))
    out = options.out
    out.mkdir(parents=True, exist_ok=True)
    x.tofile(out / "input.f32")
    write_noise(out)
    write_padded_case(model, decode, args, out)
    for n in LENGTHS:
        # The extra sample is a separate input for the completion option.
        # Always keep the original n-sample run as well.
        for extra in (0, 1) if n in (1056000, 1200000) else (0,):
            audio = np.pad(x[:n], (0, extra))
            torch.manual_seed(SEED)
            if n == 192000:
                output = decode_with_stages(model, decode, args, audio, out)
            else:
                output = decode(model, torch.device("cpu"), audio[None], args)
            waveform = np.asarray(output, dtype="<f4")[:n]
            if waveform.shape != (n,) or not np.isfinite(waveform).all():
                raise ValueError(f"Invalid reference at length {n}")
            waveform.tofile(out / f"{n}-{extra}.pt")
            print(n, extra, "tail peak", abs(waveform[-24000:]).max(), flush=True)


if __name__ == "__main__":
    main()
