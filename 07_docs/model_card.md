# Model card (fill after training)

| Field | Entry |
|---|---|
| Model | MMS-TTS Twi (aka) fine-tuned on 140 team-written school sentences read by one consenting adult speaker |
| Base model | facebook/mms-tts-aka (CC-BY-NC 4.0) |
| Training | finetune-hf-vits, LR 2e-5, step cap 2,000, 5 seeds, checkpoint by validation machine CER |
| Intended use | Offline read-aloud of short Asante Twi school sentences on a Raspberry Pi 5, for research |
| Not for | Commercial use (licence), impersonating the speaker, any use the speaker did not consent to |
| Evaluation | Listener dictation CER and MOS (48 adults), machine CER, device cost. See Tables 1 to 4 |
| Known limits | One speaker, adult listeners, school sentences of 1 to 14 s, English loanwords |
| Release | Only if the speaker ticked the release box. Licence CC-BY-NC 4.0 |
