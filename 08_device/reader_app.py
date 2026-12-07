"""Offline reader on the Pi 5: two buttons, Next and Repeat. Plays Pi-generated clips and logs each press.

Run on the Pi:  python 08_device/reader_app.py --clips 02_data/interim/clips --voice MAIN_school140_int8_t33 --phase beta
--voice keeps only clips whose file name starts with that system, precision and training seed (t0 for public voices,
the median seed from 08_listening_assign.py for fine-tuned ones), so the reader plays one voice in sentence order.
Buttons (gpiozero, BCM numbering): Next on GPIO17, Repeat on GPIO27 (CHECK against your wiring, Appendix B).
Audio plays with 'aplay' on the USB speaker (the Pi 5 has no 3.5 mm audio jack). A new press stops the clip
that is playing. response_sec is the time from the press until playback has started, not the clip length.
No network is used. No user data is stored: the log holds the button, clip name, response time and phase only.
Test without a Pi:  python 08_device/reader_app.py --simulate "n,n,r,n"
"""
import argparse
import csv
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Reader:
    def __init__(self, clips, phase, log_path, player=None):
        self.clips, self.i, self.phase, self.log_path = clips, -1, phase, log_path
        self.player = player or self._aplay
        self.proc = None

    def _aplay(self, p):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()                      # a new press stops the clip that is playing
        self.proc = subprocess.Popen(["aplay", "-q", str(p)])

    def press(self, button):
        t0 = time.perf_counter()
        if button == "next":
            self.i = min(self.i + 1, len(self.clips) - 1)
        elif button != "repeat":
            raise ValueError("button must be next or repeat")
        if self.i < 0:
            return None
        clip = self.clips[self.i]
        self.player(clip)
        self._log(button, clip, time.perf_counter() - t0)
        return clip

    def _log(self, button, clip, sec):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "button", "clip", "response_sec", "phase"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), button, Path(clip).name, round(sec, 4), self.phase])


def select_clips(folder, voice=""):
    """Clips for one voice, in sentence order. An empty voice keeps every clip."""
    return sorted(p for p in Path(folder).glob("*.wav") if p.name.startswith(voice))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="02_data/interim/clips")
    ap.add_argument("--phase", default="alpha", choices=["alpha", "beta", "measure", "demo"])
    ap.add_argument("--voice", default="", help="file-name prefix: system_precision_tSEED, for example MAIN_school140_int8_t33")
    ap.add_argument("--simulate", default="")
    a = ap.parse_args()
    log = ROOT / "05_experiments" / "logs" / f"reader_{a.phase}.csv"
    if a.simulate:
        r = Reader([f"clip_{k}.wav" for k in range(5)], a.phase, log, player=lambda p: None)
        for b in a.simulate.split(","):
            print(r.press("next" if b.strip() == "n" else "repeat"))
        return
    clips = select_clips(ROOT / a.clips, a.voice)
    if not clips:
        raise SystemExit(f"No clips in {a.clips}. Generate them first with 04_src/03_synthesise.py --write-audio")
    from gpiozero import Button          # on the Pi only
    from signal import pause
    r = Reader(clips, a.phase, log)
    Button(17, bounce_time=0.05).when_pressed = lambda: r.press("next")     # 50 ms debounce: one press, one log line
    Button(27, bounce_time=0.05).when_pressed = lambda: r.press("repeat")
    print("[ready] Press Next to start. Ctrl+C to stop.")
    pause()


if __name__ == "__main__":
    main()
