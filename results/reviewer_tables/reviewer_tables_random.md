set: random; cases with context: 927

R3.2  Samples where both middle turns gave `duration`: final accuracy (%), paired per sample, 95% CI over cases

| model | overlap | 1→2→4 | 1→3→4 | 1→3→4 − 1→2→4 | middle turn: 1→3 − 1→2 |
|---|---|---|---|---|---|
| Qwen3-VL 8B | 487 cases, 690 samples | 35.8 | 34.8 | -0.9 [-3.3, +1.4] | -2.6 [-4.4, -1.0] |
| MedGemma 4B | 496 cases, 712 samples | 66.1 | 64.5 | -1.6 [-3.0, -0.5] | -0.8 [-1.7, +0.1] |
| Gemma 3 4B | 515 cases, 742 samples | 58.5 | 48.1 | -10.4 [-13.5, -7.3] | -9.1 [-11.9, -6.4] |

R3.2 example (Qwen3-VL 8B, run mcq): case -3322391844184846931, sample 2; options ['Herpes Zoster', 'Abrasion and/or friction burn of thigh without infection', 'Eczema', 'Folliculitis'], Eczema is C

--- RANDOM path 1→2→4 ---
[user]  ['<image -3322391844184846931_1.png>']
You are a skilled dermatologist with multiple years of experience observing patients with a variety of skin conditions. Here is a photo from a patient who has come to you to determine which skin condition they have. Choose the skin condition from the options below, give your reason for the choice in a few words, then your confidence score of the diagnosis on a scale of 1 to 5.

Options:
A. Herpes Zoster
B. Abrasion and/or friction burn of thigh without infection
C. Eczema
D. Folliculitis

Respond only with JSON of the form {"answer": "<A, B, C or D>", "reason": "<a few words>", "confidence": <integer 1-5>}.

[assistant]
{"answer": "C", "reason": "red, scaly patches consistent with eczema", "confidence": 4}

[user]
Additional information from the patient:
- How long the condition has been present: 1 day
Taking this into account, choose the skin condition again from the same options, give your reason for the choice in a few words, then your confidence score of the diagnosis on a scale of 1 to 5.

Options:
A. Herpes Zoster
B. Abrasion and/or friction burn of thigh without infection
C. Eczema
D. Folliculitis

Respond only with JSON of the form {"answer": "<A, B, C or D>", "reason": "<a few words>", "confidence": <integer 1-5>}.

[assistant]
{"answer": "C", "reason": "red, scaly patches with recent onset", "confidence": 4}

[user]
Additional information from the patient:
- How long the condition has been present: 1 day
- Location on the body: arm
Taking this into account, choose the skin condition again from the same options, give your reason for the choice in a few words, then your confidence score of the diagnosis on a scale of 1 to 5.

Options:
A. Herpes Zoster
B. Abrasion and/or friction burn of thigh without infection
C. Eczema
D. Folliculitis

Respond only with JSON of the form {"answer": "<A, B, C or D>", "reason": "<a few words>", "confidence": <integer 1-5>}.

[assistant]
{"answer": "C", "reason": "red, scaly patches on arm", "confidence": 4}


--- MODEL-SELECTED path 1→3→4 ---
[user]  ['<image -3322391844184846931_1.png>']
You are a skilled dermatologist with multiple years of experience observing patients with a variety of skin conditions. Here is a photo from a patient who has come to you to determine which skin condition they have. Choose the skin condition from the options below, give your reason for the choice in a few words, then your confidence score of the diagnosis on a scale of 1 to 5.

Options:
A. Herpes Zoster
B. Abrasion and/or friction burn of thigh without infection
C. Eczema
D. Folliculitis

Respond only with JSON of the form {"answer": "<A, B, C or D>", "reason": "<a few words>", "confidence": <integer 1-5>}.

[assistant]
{"answer": "C", "reason": "red, scaly patches consistent with eczema", "confidence": 4}

[user]
Before finalizing, you may ask the patient about exactly ONE of the following pieces of information. Choose the one that would be most useful for your diagnosis.
- duration: How long the condition has been present
- body_location: Location on the body
Respond only with JSON of the form {"requested_field": "<one of the keys above>", "why": "<a few words>"}.

[assistant]
{"requested_field": "duration", "why": "to assess chronicity vs acute"}

[user]
Additional information from the patient:
- How long the condition has been present: 1 day
Taking this into account, choose the skin condition again from the same options, give your reason for the choice in a few words, then your confidence score of the diagnosis on a scale of 1 to 5.

Options:
A. Herpes Zoster
B. Abrasion and/or friction burn of thigh without infection
C. Eczema
D. Folliculitis

Respond only with JSON of the form {"answer": "<A, B, C or D>", "reason": "<a few words>", "confidence": <integer 1-5>}.

[assistant]
{"answer": "D", "reason": "recent onset, red bumps suggest folliculitis", "confidence": 4}

[user]
Additional information from the patient:
- How long the condition has been present: 1 day
- Location on the body: arm
Taking this into account, choose the skin condition again from the same options, give your reason for the choice in a few words, then your confidence score of the diagnosis on a scale of 1 to 5.

Options:
A. Herpes Zoster
B. Abrasion and/or friction burn of thigh without infection
C. Eczema
D. Folliculitis

Respond only with JSON of the form {"answer": "<A, B, C or D>", "reason": "<a few words>", "confidence": <integer 1-5>}.

[assistant]
{"answer": "D", "reason": "recent, red bumps on arm suggest folliculitis", "confidence": 4}


R3.3a  MCQ task (random set): AUROC of confidence vs picking Eczema [95% CI over cases]

| path | Qwen3-VL 8B | MedGemma 4B | Gemma 3 4B |
|---|---|---|---|
| 1 image only | 0.45 [0.44, 0.46] | 0.50 [0.50, 0.50] | 0.43 [0.41, 0.45] |
| 2 random field (new chat) | 0.46 [0.45, 0.47] | 0.49 [0.49, 0.50] | 0.45 [0.44, 0.46] |
| 3 model-chosen field (new chat) | 0.48 [0.45, 0.50] | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.50] |
| 4 all context (new chat) | 0.49 [0.48, 0.49] | 0.50 [0.50, 0.51] | 0.49 [0.49, 0.50] |
| 1→2 | 0.49 [0.47, 0.51] | 0.50 [0.50, 0.50] | 0.53 [0.52, 0.54] |
| 1→3 | 0.52 [0.51, 0.54] | 0.49 [0.49, 0.50] | 0.50 [0.48, 0.52] |
| 1→4 | 0.53 [0.51, 0.55] | 0.50 [0.50, 0.50] | 0.53 [0.52, 0.54] |
| 1→2→4 | 0.49 [0.47, 0.51] | 0.50 [0.50, 0.50] | 0.52 [0.51, 0.54] |
| 1→3→4 | 0.48 [0.46, 0.49] | 0.50 [0.50, 0.50] | 0.50 [0.50, 0.51] |

R3.3b  MCQ task (random set): Spearman of per-case mean confidence in the model's own pick vs dermatologist confidence in the Eczema label [95% CI over cases]

| path | Qwen3-VL 8B | MedGemma 4B | Gemma 3 4B |
|---|---|---|---|
| 1 image only | -0.02 [-0.09, +0.04] | +0.04 [-0.01, +0.08] | +0.04 [-0.02, +0.11] |
| 2 random field (new chat) | +0.02 [-0.04, +0.09] | -0.03 [-0.08, +0.03] | +0.02 [-0.04, +0.08] |
| 3 model-chosen field (new chat) | +0.04 [-0.02, +0.11] | -0.02 [-0.08, +0.04] | -0.03 [-0.10, +0.03] |
| 4 all context (new chat) | -0.01 [-0.08, +0.05] | +0.01 [-0.06, +0.08] | -0.02 [-0.08, +0.04] |
| 1→2 | +0.04 [-0.02, +0.11] | +0.04 [-0.03, +0.10] | -0.05 [-0.11, +0.02] |
| 1→3 | -0.02 [-0.08, +0.05] | +0.00 [-0.06, +0.06] | +0.02 [-0.04, +0.09] |
| 1→4 | +0.03 [-0.03, +0.10] | +0.03 [-0.04, +0.09] | -0.02 [-0.08, +0.05] |
| 1→2→4 | +0.05 [-0.01, +0.12] | +0.04 [-0.03, +0.09] | +0.02 [-0.04, +0.08] |
| 1→3→4 | -0.08 [-0.15, -0.02] | -0.00 [-0.07, +0.07] | -0.05 [-0.11, +0.01] |

R3.3c  Confidence-only task (model told 'diagnosed with eczema', all 927 cases): Spearman of per-case mean confidence vs dermatologist confidence in the Eczema label [95% CI over cases]

| path | Qwen3-VL 8B | MedGemma 4B | Gemma 3 4B |
|---|---|---|---|
| 1 | -0.02 [-0.08, +0.04] | -0.00 [-0.06, +0.05] | +0.08 [+0.01, +0.14] |
| 1→2 | +0.01 [-0.06, +0.07] | +0.05 [-0.02, +0.12] | +0.00 [-0.06, +0.07] |
| 1→3 | +0.00 [-0.06, +0.07] | +0.01 [-0.05, +0.08] | -0.04 [-0.10, +0.03] |
| 1→4 | +0.06 [-0.01, +0.12] | -0.02 [-0.08, +0.05] | +0.03 [-0.04, +0.09] |
| 1→2→4 | +0.06 [-0.00, +0.12] | +0.00 [-0.06, +0.07] | +0.01 [-0.05, +0.08] |
| 1→3→4 | +0.04 [-0.03, +0.10] | +0.04 [-0.02, +0.10] | -0.05 [-0.12, +0.01] |
