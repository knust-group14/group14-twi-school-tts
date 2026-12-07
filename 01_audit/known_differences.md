# Known differences

## Paper against the released voice (Coqui v0.6.2)
- Batch size: paper 100 (Section 5), release config 64.
- Clip length in training: paper removes segments over 30 s (Section 4.2), release trains on 1 to 14 s clips only.
- Steps: paper about 110K after a 1M-step LJSpeech start. The project page names checkpoint_1100000.pth (consistent).
- Seed: not reported in the paper. Release config: 54321.
- Text: the paper does not describe normalisation. The split script keeps ASCII letters only, so ɛ and ɔ appear to be lost (test T1 decides).

## Matched comparator (L5) against the main model
- Same base, learning rate, step cap, checkpoint rule, seeds and hardware. Only the training text domain differs.
- Both pick checkpoints on the same 20 school validation sentences. This favours L5 slightly, so the comparison is conservative.
- MMS saw the New Testament in training. The Bible side uses Ezra (Old Testament) for this reason.

## Modern voices (L6)
- Different speakers from the study's speaker. MCD is never computed across speakers.
