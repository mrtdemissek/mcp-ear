# mcp-ear 👂

**An ear for AI assistants.** Language models like Claude can *talk* about sound, and some can even *generate* it — but most can't listen. `mcp-ear` is an [MCP](https://modelcontextprotocol.io) server that lets Claude (or any MCP client) listen to audio on your computer, and report it the way a person would hear it:

- 👂 **Listen like a person** — one call (`perceive`) gives the gist, anything alarming, which sounds happen when, the voice, music, background, how it *feels* and where it is, in the order human attention works
- 🐕 **Recognize sounds** — 521 everyday sound classes: dog bark, cat meow/purr, birds, car, motorcycle, engine idling or revving, a car passing by, siren, wind, rain, door, knock, glass breaking, cough, sneeze, laughter, crying…
- 🎭 **Hear how someone sounds** — emotion (angry, happy, sad, fearful, disgusted, neutral, plus energy and positive/negative tone), and voice condition: hoarse, breathy, strained, tired, whispering, cold/illness cues — optionally compared with that person's normal voice
- 🧠 **Perceive, not just measure** — perceived loudness (sones), sharpness, roughness, throbbing, tonality, pleasantness and annoyance; sudden startling moments; background vs foreground; room size from reverberation; left/right direction and movement; approaching, receding or passing by (Doppler)
- 🗣️ **Hear speech** — transcribe it with a local Whisper model (90+ languages, offline, free)
- 🎵 **Hear music** — mood, style, instruments, tempo, beat, pitch range, melody notes, musical key
- 👁️ **See sound** — a spectrogram image, so a vision-capable model can literally look at what it sounds like
- 🎙️ **Listen live** — optionally record from the microphone

Everything runs on your own machine. No API keys, no audio leaves your computer.

[Türkçe README](README.tr.md)

## What it looks like

> **You:** Listen to `C:\recordings\street.wav`. What's going on?
>
> **Claude:** *(calls `perceive`)* About 20 seconds with wind in the background: someone is talking right in front of you, in a low, somewhat negative-sounding voice. A dog barks twice on your right, at about 4 s and 11 s (both made me jump: sudden, loud). From 13 s a vehicle comes from the far left and passes to the right, getting louder and then fading. Underneath there's a steady low rumble. The voice may sound a bit rough, but the recording is noisy, so I wouldn't read much into that.

Here is the real `narrative` that `perceive` returned for a 20-second stereo test scene mixed from public recordings (an actor from CREMA-D reading sentences in a *sad* voice in the center, two real dog barks from ESC-50 panned right, an engine recording moved past from left to right, and wind):

```text
Gist: 20 s of speech (39%), vehicle & engine (24%), object & material (12%) and animal (12%).
Startle: sudden jump of 17 dB at 4.0s: dog.
Startle: sudden jump of 22 dB at 11.0s: dog.
Heard: speech 5 times (0.0s, 2.9s, 5.8s, 8.2s...) [center]; rumble 3 times (1.9s, 4.3s, 17.8s) [moves from center to right]; dog (bark, bow-wow) 2 times (3.4s, 10.1s) [right]; vehicle (car) 13.0s-18.7s [moves from far left to right; comes closer then moves away (or swells and fades)]; white noise at 17.8s [center].
Voice: low-pitched voice (~133 Hz), normal pace, lively intonation, normal effort. Emotion: moderate-energy, negative; sounds most like 'disgusted' (fairly clear).
Voice condition: hoarse or rough: possible (weak voice periodicity (CPPS 4.5 dB); but the recording is noisy (speech only ~11 dB above the background), which mimics a rough voice).
Background: low rumble (traffic, engine, air conditioning, wind on the mic); foreground partly masked by background.
Feel: loud (at a typical listening volume), dull / warm, slightly rough, steady, mixed tone and noise; overall pleasant.
Space: sound sits center, moderately wide.
```

It gets the dog (and that it's on the right), the vehicle passing left to right, and the noise caveat on the voice. It also shows the limits: the actor was performing *sadness* and the model heard "disgusted" — it got the negative tone, not the exact emotion — and the wind is heard as "rumble" and "white noise". Behind the narrative, the full result has every detail (sound timeline with confidences, emotion probabilities, voice measurements, loudness in sones, etc.).

The spectrogram tool returns an image like this (waveform on top; time → right, pitch ↑ up, brightness = loudness; cyan line = detected pitch):

![spectrogram example](docs/spectrogram-example.png)

## Tools

| Tool | What it does |
|---|---|
| `perceive` | **Start here.** Listens like a person: scene and sound timeline, alarms and startling moments, the voice (emotion, condition, words), music, background, perceived feel, room, direction and motion. Returns a short `narrative` plus details |
| `identify_sounds` | Sound-event recognition (521 AudioSet classes via YAMNet): main sounds, timeline with confidence, alternatives for ambiguous sounds (`or_maybe`), indoor/outdoor guess, sounds that demand attention, coughs/sighs/laughter |
| `find_sound` | Does a specific sound occur, and when? e.g. `["dog", "glass", "door"]`. Unknown names (like "window opening") get suggestions of classes that sound like it ("Sliding door", "Squeak", "Creak"…) |
| `hear_voice` | How the speaker sounds: emotion probabilities, energy (arousal) and tone (valence), intonation, pace, pauses, vocal effort, voice condition (hoarse, breathy, strained, tired, whisper, illness cues) with the evidence, emotion over time. `baseline_path` compares with the same person's normal voice |
| `listen` | Speech or sung lyrics → text with timestamps (optional per-word timing), auto language detection. `mode`: `speech`, `music` or `auto`. Known Whisper hallucinations ("Thanks for watching", subtitle credits) are filtered out |
| `analyze` | Loudness & dynamics, silences, tempo & beat steadiness, pitch range & common notes, key estimate, energy per frequency band, plain-language hints |
| `melody` | The note sequence (e.g. `C4 D4 E4 F4 G4`) with timing and tuning in cents |
| `spectrogram` | PNG image: waveform + mel spectrogram + pitch contour |
| `audio_info` | Duration, sample rate, channels, format |
| `record` | Record N seconds from the microphone to a WAV (optional, needs `mcp-ear[mic]`) |

All tools take an absolute file `path`, and most accept `start` / `duration` (seconds) to focus on part of a long file.

**Formats:** WAV, FLAC, OGG and MP3 work out of the box. M4A, AAC, OPUS, WEBM and video files (MP4, MOV…) need [ffmpeg](https://ffmpeg.org/download.html) on your PATH.

## How the ear works

**Recognizing sounds.** [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) (Google, trained on AudioSet) scores 521 sound classes for every ~1 s of audio, every 0.48 s. mcp-ear runs YAMNet's original weights through a small numpy re-implementation, so there's no TensorFlow or PyTorch to install, and it works the same on Windows, macOS and Linux. On top of the raw scores it does what a listener does: merges detections into events on a timeline, drops "Animal" when it already knows it's a "Dog", groups sounds into everyday categories, flags sounds people react to (alarms, screams, breaking glass, a baby crying, a knock at the door), and reports a second guess when a sound is ambiguous. Without any tuning it names the right sound among its top 5 guesses for **318 of the 400 clips (80%)** in fold 1 of the [ESC-50](https://github.com/karolpiczak/ESC-50) environmental sound benchmark (50 categories); the misses are human-like confusions (a creaking door heard as crying, a washing machine as an engine).

**Reading a voice.** People hear mood and health in a voice through a handful of cues, and mcp-ear measures the same ones: pitch level, range and movement; loudness and its variation; speaking rate (syllable nuclei), pauses; and voice quality with [Praat](https://www.fon.hum.uva.nl/praat/) — jitter, shimmer, harmonics-to-noise ratio, cepstral peak prominence (the standard clinical measures of hoarseness), spectral tilt (vocal effort), formants (articulation). A small emotion model (logistic regression on these cues, MFCC statistics and YAMNet's embedding) was trained on [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (7,442 clips, 91 actors, 6 emotions). On speakers it never saw during training it picks the right emotion **54%** of the time (balanced accuracy over 6 emotions; chance is 17%). For comparison, the CREMA-D authors report that human raters identified the intended emotion from the voice alone about 41% of the time. Voice condition (hoarse, breathy, strained, tired, whisper) is judged against healthy-voice norms from the same data, or against the speaker's own normal voice if you give a `baseline_path`. Coughs, sneezes, sniffs, throat clearing, wheezing, sighs, laughter and crying come from YAMNet. Script: `training/train_emotion.py`.

**Perceiving.** The ear doesn't hear decibels. mcp-ear models: perceived loudness (Zwicker-style specific loudness with masking spread, in sones and phons; plus ITU-R BS.1770 LUFS), sharpness (DIN 45692, acum), roughness (asper) and fluctuation strength (vacil) from the modulation of critical-band envelopes, tonality, Aures/Fastl sensory pleasantness and Zwicker psychoacoustic annoyance. The models are checked against the definitions of their units (1 kHz at 40 dB = 1 sone, 60 dB ≈ 4 sones, 80 dB ≈ 16; critical-band noise at 1 kHz = 1 acum; 70 Hz modulation = 1 asper; 4 Hz modulation = 1 vacil). It also separates a steady background (hum, hiss, rumble) from the foreground, catches sudden level jumps a person would flinch at, estimates reverberation time (room size) from how sound dies away, localizes stereo sound from level and time differences between channels (like the two ears), and detects approach, retreat and the Doppler pitch drop of something passing by.

## Install

You need Python 3.10+. The easiest way is [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs and runs it in one step.

### Claude Code

```bash
claude mcp add ear -- uvx --from git+https://github.com/mrtdemissek/mcp-ear mcp-ear
```

### Claude Desktop

Open *Settings → Developer → Edit Config* and add this to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "ear": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/mrtdemissek/mcp-ear", "mcp-ear"]
    }
  }
}
```

Restart Claude Desktop. Then ask it to listen to a file by its full path.

### Without uv

```bash
pip install git+https://github.com/mrtdemissek/mcp-ear
```

Then use `mcp-ear` as the command in the configs above (no `args`).

> **First run:** the dependencies are a few hundred MB. The first sound-recognition call downloads the YAMNet weights (15 MB, checksum-verified), and the first transcription downloads the Whisper model (`small` ≈ 480 MB). After that it works offline.

**Live microphone (optional):** `pip install "mcp-ear[mic] @ git+https://github.com/mrtdemissek/mcp-ear"`, or with uv: `uvx --from "mcp-ear[mic] @ git+https://github.com/mrtdemissek/mcp-ear" mcp-ear`.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MCP_EAR_WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`. Bigger = more accurate, slower. For songs and non-English speech, `medium` or larger is noticeably better |
| `MCP_EAR_DEVICE` | `auto` | `auto`, `cpu` or `cuda`. With `auto`, a GPU is used when available; if the CUDA libraries are missing it falls back to CPU by itself |
| `MCP_EAR_COMPUTE_TYPE` | `default` (`int8` on CPU) | Passed to faster-whisper |
| `MCP_EAR_CACHE` | user cache folder | Where downloaded weights are kept |
| `MCP_EAR_YAMNET_WEIGHTS` | — | Path to a local `yamnet.h5` (for fully offline installs) |
| `MCP_EAR_FULL_SCALE_SPL` | `93` | Assumed playback level (dB SPL of a full-scale signal) for absolute loudness in sones |

In Claude Desktop, set them with an `"env": { "MCP_EAR_WHISPER_MODEL": "medium" }` block next to `"args"`.

## Honest limitations

- It **analyzes** sound; it doesn't *experience* it. Labels, emotions and "feel" words are model outputs and heuristics, and Claude is told to relay them as impressions.
- **Emotion from voice alone is uncertain, even for people.** The model was trained on acted English speech; real emotions are subtler, and other languages and cultures shift the cues. It's most useful for clear contrasts (calm vs. angry, upbeat vs. down) and for changes against the same person's baseline. Weigh it with the words and the situation.
- **Voice condition is not a diagnosis.** "Hoarse", "tired" or "illness cues" describe how the voice sounds; a bad microphone, a noisy room or a shouting actor can look similar.
- Sound recognition knows 521 AudioSet classes. Anything else (e.g. "window opening", "washing machine") can only be approached through related classes (squeak, creak, sliding door; whir, rumble), and some sounds are genuinely confusable.
- A file doesn't know how loud it will be played: absolute loudness assumes a typical volume (`MCP_EAR_FULL_SCALE_SPL`). Comparisons are more reliable than absolute values. Direction needs a stereo recording; distance is only coarse.
- Sung lyrics are much harder than speech: expect misheard words, especially with the `small` model.
- `melody` works best on a single voice or instrument. Key and tempo estimates can be off by an octave (60 vs 120 BPM) or land on the relative key.

## Roadmap

- [x] Sound event recognition (YAMNet, 521 classes)
- [x] Emotion and voice condition from speech
- [x] Psychoacoustic perception, space and motion
- [x] Live microphone recording
- [ ] Speaker diarization ("who spoke when")
- [ ] Open-vocabulary sound search (CLAP: "find the window opening")
- [ ] Continuous live listening (wake on a sound)
- [ ] PyPI release (`uvx mcp-ear`)

Contributions are welcome. Open an issue or PR.

## Development

```bash
git clone https://github.com/mrtdemissek/mcp-ear
cd mcp-ear
python -m venv .venv
.venv/bin/pip install -e ".[dev]"      # Windows: .venv\Scripts\pip
.venv/bin/pytest
```

The tests synthesize sounds with known answers (an A4 note, a C major scale, a 120 BPM click track, white noise, reference tones for sones/acum/asper/vacil, a reverberant room, a source moving left to right, a passing car with Doppler shift, a synthetic voice made hoarse) and check that the ear hears them correctly. The sound-recognition tests download the YAMNet weights once.

## How it works

- Audio decoding: [soundfile](https://github.com/bastibe/python-soundfile), with [ffmpeg](https://ffmpeg.org) as a fallback
- Speech: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (OpenAI Whisper on CTranslate2)
- Sound events: [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) weights, run in numpy
- Voice: [Praat](https://www.fon.hum.uva.nl/praat/) via [parselmouth](https://github.com/YannickJadoul/Parselmouth); emotion model trained on [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)
- Music & signal analysis: [librosa](https://librosa.org) (pYIN pitch tracking, beat tracking, chroma, Krumhansl–Kessler key profiles), [scipy](https://scipy.org)
- Images: [matplotlib](https://matplotlib.org)
- Protocol: the official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (v1 and v2 both supported)

## License

MIT. Third-party models and data (YAMNet, AudioSet class map, CREMA-D-derived emotion model) are listed with their licenses in [NOTICE.md](NOTICE.md).
