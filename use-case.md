# Drafting a clinical handover offline

A nurse at a clinic with intermittent connectivity needs to brief the clinician taking over a patient’s care. The available note might mix a patient’s account, a relative’s history, observed measurements and tests still awaiting results. The aim is to turn those fragments into a handover the receiving clinician can check against the original note. The research prototype accepts de-identified English notes. [Offline workspace](clinical-handover/offline/README.md)

## One note, two outputs

The worker pastes an English note and selects **Generate handover**. The local Qwen3.5-4B first writes a short narrative. Each paragraph links to the numbered excerpts it used. A second request gives the same original note to the trained extraction prompt. The app displays those findings in a table below the narrative.

| Structured section | A distinction the clinician needs to see |
| --- | --- |
| Symptoms | A patient who denies chest pain has explicitly reported its absence. |
| History | Diabetes reported in the patient’s father belongs to the father. |
| Observations | A measured blood pressure retains its recorded value and units. |
| Medications | Previous insulin use leaves current use open unless the note establishes it. |
| Allergies | A possible penicillin allergy retains the uncertainty in the note. |
| Uncertainty | A request to rule out pneumonia leaves the diagnosis unconfirmed. |
| Missing information | A blood pressure explicitly marked unrecorded remains missing. |

The reviewer checks consequential facts, attributions and omissions against the source before relying on a draft. A valid citation can still accompany an incorrect interpretation. In the laptop study, one structurally valid handover omitted a requested echocardiogram. [Model card and observed errors](clinical-handover/offline/MODEL_CARD.md)

The reviewer can share a de-identified handover and its findings with Gemini to generate and hear a plain-language explanation in one of six languages. When the source note and local output document an urgent referral, the workspace quotes the source wording. The reviewer can also search a town, postcode or approximate device location for hospitals or clinics. The directory sends the selected location and facility type to Google and displays the places with their Maps citations. [Using the optional online tools](clinical-handover/offline/README.md#optional-online-tools)

## What the study tested

Can response-based distillation from GLM 5.3 help a small model preserve clinical meaning in a structured handover? Distil Labs trained and compared Qwen students at 0.6B, 0.8B, 2B and 4B parameters. The selected Qwen3.5-4B learned from 18,319 pairs and runs locally as a 2.52 GiB Q4_K_M model. The cloud study measured reference agreement and audited source fidelity. [Experiments and charts](clinical-handover/research-writeup/article.md)

The default laptop app also uses that checkpoint to draft prose. In a separate experiment, we trained Qwen directly on teacher-written, source-cited handovers. The released 3,000-pair Qwen3.5-4B passed blinded AI source review on 52 of 60 notes, with critical errors on six. Routine clinical use would require independent clinical validation. [Public model](model/README.md) · [Narrative study and charts](clinical-handover/research-writeup/narrative-study/article.md)
