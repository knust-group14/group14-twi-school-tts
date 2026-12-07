"""One client for every voice. Backends: mock (demo), coqui (L4), hf_vits (MMS family), sherpa (nano-twi),
piper (stable-twi-tts), espeak (L1), human (recorded readings).

Real backends are imported only when used, so the demo needs no heavy packages.
Every call takes one fixed seed, because VITS samples noise when it speaks.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import mock


class Voice:
    def __init__(self, name: str, spec: dict, mode: str, model_dir: Path | None = None, precision: str = "fp32", threads: int = 4):
        self.name, self.spec, self.mode = name, spec, mode
        self.backend = "mock" if mode == "demo" else spec["backend"]
        self.model_dir, self.precision, self.threads = model_dir, precision, threads
        self._impl = None

    # ------------------------------------------------------------------ loaders
    def load(self):
        t0 = time.perf_counter()
        b = self.backend
        if b == "mock" or b == "human":
            self._impl = None
        elif b == "coqui":                       # NOT TESTED HERE: needs coqui-tts and the released voice
            from TTS.api import TTS
            self._impl = TTS(model_path=str(self.model_dir / "model_file.pth"), config_path=str(self.model_dir / "config.json"))
        elif b == "hf_vits":                     # NOT TESTED HERE: needs transformers and the model files
            if self.precision == "fp32" and not (self.model_dir and (self.model_dir / "model.onnx").exists()):
                from transformers import VitsModel, AutoTokenizer
                src = str(self.model_dir) if self.model_dir else self.spec["source"]
                self._impl = (VitsModel.from_pretrained(src), AutoTokenizer.from_pretrained(src))
            else:
                import onnxruntime as ort
                from transformers import AutoTokenizer
                so = ort.SessionOptions()
                so.intra_op_num_threads = self.threads
                onnx = self.model_dir / ("model_int8.onnx" if self.precision == "int8" else "model.onnx")
                self._impl = (ort.InferenceSession(str(onnx), so), AutoTokenizer.from_pretrained(str(self.model_dir)))
        elif b == "sherpa":                      # NOT TESTED HERE: needs sherpa-onnx and the nano-twi bundle
            import sherpa_onnx
            d = self.model_dir
            cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(acoustic_model=str(d / "twi_ep045_steps4.onnx"),
                    vocoder=str(d / "vocos-22khz-univ.onnx"), tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data")),
                num_threads=self.threads))
            self._impl = sherpa_onnx.OfflineTts(cfg)
        elif b in ("piper", "espeak"):           # NOT TESTED HERE: command-line tools on the Pi
            self._impl = None
        else:
            raise ValueError(f"Unknown backend {b}")
        return time.perf_counter() - t0

    # ------------------------------------------------------------------ synthesis
    def synth(self, text: str, seed: int, out_wav: Path | None = None) -> tuple[float, float]:
        """Speak text. Returns (seconds of audio, seconds taken). Writes a WAV when out_wav is given."""
        b = self.backend
        t0 = time.perf_counter()
        sr = 22050
        if b == "mock":
            audio_sec = mock.mock_duration(text)
            elapsed = mock.mock_latency(self.name, self.precision, self.threads, audio_sec, seed)
            if out_wav:
                mock.write_wav(out_wav, mock.mock_waveform(text, self.name, seed))
            return audio_sec, elapsed
        if b == "coqui":
            import torch
            torch.manual_seed(seed)
            wav = np.asarray(self._impl.tts(text=text), dtype=np.float32)
            sr = self._impl.synthesizer.output_sample_rate
        elif b == "hf_vits":
            import torch
            model, tok = self._impl
            torch.manual_seed(seed)
            ids = tok(text, return_tensors="pt")
            if hasattr(model, "run"):            # ONNX session
                wav = model.run(None, {"input_ids": ids["input_ids"].numpy()})[0].squeeze()
            else:
                with torch.no_grad():
                    wav = model(**ids).waveform.squeeze().numpy()
                sr = model.config.sampling_rate
        elif b == "sherpa":
            audio = self._impl.generate(text, sid=0, speed=1.0)
            wav, sr = np.asarray(audio.samples, dtype=np.float32), audio.sample_rate
        elif b == "human":
            raise RuntimeError("Human readings are recordings, not synthesis. Use 02_data/recordings.")
        else:
            raise RuntimeError(f"Backend {b} is run from the command line on the Pi. See 08_device/README.md")
        elapsed = time.perf_counter() - t0
        if out_wav:
            mock.write_wav(out_wav, wav / max(1e-6, float(np.abs(wav).max())), sr)
        return len(wav) / sr, elapsed
