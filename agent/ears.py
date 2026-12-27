# /// script
# requires-python = ">=3.12"
# dependencies = ["sherpa-onnx==2.0.4", "sounddevice", "mcp==2.4.1", "numpy"]
# ///
"""Say it instead of typing it. This writes down what you say and hands it to the arm's brain, also while the arm is at something else.

    uv run agent/ears.py                  hold F8, speak, let go
    uv run agent/ears.py --open           that, and without the key whatever begins with "robot", like "Robot, put the pen in the cup"
    uv run agent/ears.py order.wav        a recording in place of the microphone: 16 kHz, 16 bit, mono

The first time it fetches the speech model, 660 MB. The sound stays on this PC, and is only kept with --keep. The words go to Claude, as when you type them.
"Stop" works too, but it takes a second or two, and beside the whirring arm it's often misheard: in an emergency press F1.
"""
import argparse
import asyncio
import ctypes
import os
import queue
import re
import signal
import time
import wave
from collections import deque
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import sherpa_onnx
from mcp.client import Client

F8 = 0x77  # F1 to F4 and F6 stop the arm, and F5 is the browsers'
RATE, BLOCK = 16000, 512  # that is 32 ms
MODEL = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"  # Nvidia's Parakeet, CC BY 4.0
CACHE = Path(__file__).parent.parent / ".cache"
SPEECH = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"  # tells speech from noise, MIT
HUM = re.compile(r"\b(mm+|hmm+|uh|um)\b\W*", re.I)  # what the arm's whine becomes, also in front of a "stop"
BEFORE = r"\W*(?:(?:please|no|wait|ok|okay|oh|hey|hi|yo|whoa|so|and|just|now|you|can)\W+)*"  # what people say before that
STOP = re.compile(BEFORE + r"(?:(?:the\W+)?(?:robots?|arm)\W+)*" + BEFORE + r"(?:stop|halt|freeze)\b.*|.*\brobots?\W+(?:please\W+)?(?:stop|halt|freeze)\b.*", re.I | re.S)
CALLED = re.compile(BEFORE + r"(?:robots?\b\W*)+(.*)", re.I | re.S)


def model():
    folder = CACHE / MODEL
    files = [folder / name for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")]
    if not files[-1].exists():  # it comes last, so with it the others are there too
        print("Fetching the speech model, 660 MB")
        folder.mkdir(parents=True, exist_ok=True)
        for file in files:
            urlretrieve(f"https://huggingface.co/csukuangfj/{MODEL}/resolve/main/{file.name}", file)
    return sherpa_onnx.OfflineRecognizer.from_transducer(*map(str, files), num_threads=2, model_type="nemo_transducer")


def write_down(ears, sound):
    stream = ears.create_stream()
    stream.accept_waveform(RATE, np.frombuffer(sound, np.int16).astype(np.float32) / 32768)
    ears.decode_stream(stream)
    return stream.result.text.strip()


def blocks(args):
    """The microphone's sound, 32 ms at a time, each with whether F8 is down."""
    import sounddevice
    ctypes.windll.user32.RegisterHotKey(None, F8, 0x4000, F8)  # or the window in front takes it too, and VS Code goes to the next problem
    heard, kept = queue.Queue(), None
    if args.keep:
        args.keep.mkdir(parents=True, exist_ok=True)
        kept = wave.open(str(args.keep / f"voice_{time.time():.3f}.wav"), "wb")  # when it began, for whoever puts it under a film
        kept.setparams((1, 2, RATE, 0, "NONE", ""))

    def listen(block, *_):  # and is F8 down now? By the time that somebody gets round to this block, it may not be any more
        if kept:
            kept.writeframes(bytes(block))  # also puts right how long it says it is, so it can end in any way
        heard.put((bytes(block), bool(ctypes.windll.user32.GetAsyncKeyState(F8) & 0x8000)))
    which = args.mic and next(i for i, d in enumerate(sounddevice.query_devices()) if args.mic in d["name"] and d["max_input_channels"])
    print("The microphone:", sounddevice.query_devices(which, "input")["name"])
    try:
        with sounddevice.RawInputStream(RATE, BLOCK, device=which, channels=1, dtype="int16", callback=listen):
            while True:
                yield heard.get()
    finally:
        if kept:
            kept.close()


def pieces(sound, speech=None):
    """What is said while F8 is down, each time as one piece. With speech also whatever else sounds like somebody who talks, until it is quiet for .7 s. And whether the key was down."""
    before = deque(maxlen=10)
    for block, down in sound:
        before.append(block)
        if down:
            said = [*before]  # people begin to speak as the key goes down
            while down:
                block, down = next(sound)
                said.append(block)
            yield b"".join(said + [next(sound)[0] for _ in range(8)]), True  # and let go on the last syllable
            before.clear()
        elif speech:
            speech.accept_waveform(np.frombuffer(block, np.int16).astype(np.float32) / 32768)
            while not speech.empty():
                yield np.int16(np.clip(np.array(speech.front.samples) * 32768, -32768, 32767)).tobytes(), False
                speech.pop()


def detector():
    file = CACHE / "silero_vad.onnx"
    if not file.exists():
        CACHE.mkdir(exist_ok=True)
        urlretrieve(SPEECH, file)
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model, config.silero_vad.min_silence_duration, config.silero_vad.max_speech_duration = str(file), .7, 20
    config.sample_rate = RATE
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)


def recording(file):
    with wave.open(str(file)) as w:
        sound = w.readframes(w.getnframes()) + bytes(2 * RATE)  # and a second of quiet
    return ((sound[i:i + 2 * BLOCK], False) for i in range(0, len(sound) - 2 * BLOCK, 2 * BLOCK))


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--open", action="store_true", help='listen without the key too, for what begins with "robot"')
    ap.add_argument("--mic", help="a part of the microphone's name (default: the one that Windows takes)")
    ap.add_argument("--keep", type=Path, metavar="FOLDER", help="keep all the sound there, for a film")
    ap.add_argument("--port", type=int, default=8013)
    args = ap.parse_args()
    ears = model()
    speech = detector() if args.open else None
    if args.files:
        said = (piece for file in args.files for piece in (pieces(recording(file), speech) if speech else [(b"".join(block for block, _ in recording(file)), True)]))
    else:
        said = pieces(blocks(args), speech)
        print("Hold F8 and say what the arm should do" + ', or say "Robot, ..."' * args.open, flush=True)
    named = 0  # when somebody has said "Robot", and nothing more yet

    async def tell(tool, **what):
        try:
            async with Client(f"http://127.0.0.1:{args.port}/mcp") as arm:  # each time anew: its server may have started again meanwhile
                await arm.call_tool(tool, what)
        except Exception as no:
            print(f"The arm didn't hear that: {no!r}"[:200], flush=True)
    while piece := await asyncio.to_thread(next, said, None):
        sound, key = piece
        began = time.time() - len(sound) / 2 / RATE - (0 if key else .7)  # a stop that came after that counts more
        words = HUM.sub("", write_down(ears, sound)).strip()
        called = CALLED.match(words)
        order, meant = called[1] if called else words, called or key or began - named < 5
        print(f"{time.strftime('%H:%M:%S')}  {words}" + "  (not for the arm)" * (not meant), flush=True)
        if STOP.fullmatch(words):
            await tell("stop")
        elif order and meant:
            await tell("order", words=order, at=began)
        named = time.time() if called and not order else 0


if __name__ == "__main__":
    signal.signal(signal.SIGINT, lambda *_: os._exit(0))  # or it would wait for the microphone's next piece first
    asyncio.run(main())
