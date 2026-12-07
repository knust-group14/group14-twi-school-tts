# Constraint register (summary from the teardown)

| ID | Constraint | Value | Anchor |
|---|---|---|---|
| C02 | Asante Twi aligned data | 74.9 h, 29,021 verses | Table 2 |
| C03 | Split | dev Ezra, test Colossians | Section 4 |
| C04 | Filters | over 30 s and under 10 characters removed, outliers beyond 3 SD | Section 4.2 |
| C08 | Alignment check | 50 pairs, EM 78% | Table 3 |
| C09 | Training | VITS, 22,050 Hz, LJSpeech start, about 110K steps, AdamW, LR 2e-4, A100 | Section 5 |
| C10 | Headline | MOS 3.07 in domain, 2.44 news, MCD 6.8 | Table 4 |
| C12 | MOS raters, SD, CI | NOT REPORTED | Section 5.1 |
| C16 | Release config | batch 64, clips 1 to 14 s, seed 54321 | config.json |
| C18 | Transcript spelling | ɛ and ɔ stripped (INFERRED, high) | split script, config, third-party rows |
