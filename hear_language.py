"""Whisper in a process of its own, for language.py. Unloading it does not give its
memory back (gigabytes stay with the process that ran it), ending the process does.

Reads an .npz of 16 kHz mono windows from stdin, writes one {language: probability}
per window to stdout as JSON. Arguments: the model's name and its threads."""

import io
import json
import sys


def main() -> None:
    try:
        # Where memory runs out all the same, this process goes, not the service.
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass  # not Linux

    import numpy as np
    from faster_whisper import WhisperModel

    windows = np.load(io.BytesIO(sys.stdin.buffer.read()))
    model = WhisperModel(sys.argv[1], device="cpu", compute_type="int8", cpu_threads=int(sys.argv[2]))
    heard = [{code: float(p) for code, p in model.detect_language(windows[name])[2]} for name in windows.files]
    json.dump(heard, sys.stdout)


if __name__ == "__main__":
    main()
