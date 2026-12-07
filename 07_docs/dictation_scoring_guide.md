# Dictation scoring guide

Listeners type exactly what they hear. The script scores every dictation the same way (04_src/scorer.py):
1. Unicode NFC, lowercase.
2. Punctuation removed, spaces collapsed.
3. Character error rate = edit distance / reference length x 100.
4. Supporting score: the same with ɛ->e and ɔ->o, which separates typing slips from hearing errors.

Rules for the team: never correct, complete or retype a listener's answer. Never look at answers to
"clean" them. A blank answer stays blank and scores as all characters missing.
