# Codebook: listening exports (Panel D and Panel M)

Source of every wording: file 07 (07_Group14_Listening_Instrument.docx) and `listening_page_text.json`, word for word.
One row per listener per clip. Practice clips are never exported. Missing value: empty cell.

| Column | Panel | Type | Codes and meaning |
|---|---|---|---|
| listener_id | both | text | D01 to D24 (Panel D), M01 to M24 (Panel M). A trailing R marks a replacement listener who took the same plan (D07R) |
| consent1 to consent5 | both | yes | The page cannot start unless all five are ticked. Rule 0 in 09_import_ratings.py drops any row without all five |
| share6 | both | yes or no | Optional archive sharing. Never removes a row. Only rows with yes may go to a controlled-access archive |
| started_at | both | date-time | ISO 8601 time the listener pressed Begin, from the laptop clock |
| session_sec | both | integer | Seconds from Begin to the last screen. Below `listening.min_session_sec` (300) the listener is flagged as speeding |
| age_band | both | text | 18-24, 25-34, 35-49, 50 or older, Prefer not to say |
| gender_band | both | text | Woman, Man, Prefer not to say |
| region_band | both | text | Ashanti / Bono, Bono East or Ahafo / Eastern / Another region of Ghana / Outside Ghana / Prefer not to say |
| twi_reading_band | both | text | Daily, Weekly, Monthly, Rarely, Prefer not to say |
| clip_id | both | text | system, precision, threads, input form and sentence id joined by `|` (for example `MAIN_school140|fp32|t0|full|S123`). Attention clips are ATTN1 and ATTN2 |
| item_type | both | text | test, repeat (hidden repeat, Panel M), attention (Panel M) |
| typed_text | D | text | What the listener typed, unchanged. Never corrected, completed or retyped. Scored by `04_src/scorer.py` |
| plays | D | integer | 1 or 2 |
| score | M | integer | 5 Excellent, 4 Good, 3 Fair, 2 Poor, 1 Bad (ITU-T P.800 absolute category rating) |

Derived in `02_data/processed/` by 09_import_ratings.py: `cer` and `cer_merged` (ɛ to e and ɔ to o) for each dictation,
and the system, sentence and side of each clip from the plan. Screening lines go to `05_experiments/logs/screening.csv`.

The sign-up sheet (first name, phone or email, time slot, eligibility, gender and region for panel quotas) is a separate file
kept by one named team member. It is never joined to the exports and is deleted when the field window closes.
