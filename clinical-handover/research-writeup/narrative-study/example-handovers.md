# Four notes, twelve cloud handovers

Each section starts with the exact numbered input sent to all three models. The reports preserve each model’s wording and the excerpt numbers it returned. Source numbers show what the model cited. They let the reader check whether the wording follows from the note. [Study comparison](article.md#the-same-note-before-and-after-fine-tuning) · [Raw final answers and fingerprints](results/example-gallery.json)

## A cut foot at the beach

MTS-Dialog by Asma Ben Abacha, Wen-wai Yim, Yadan Fan and Thomas Lin. Released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study uses an English dialogue with numbered excerpts. [Original source](https://github.com/microsoft/clinical_visit_note_summarization_corpus/blob/293e454917c562361409232f65e9d870a45af026/data/mts-dialog/MTS_Dataset_Final_200_TestSet_2.csv)

### Source note

> [1] Doctor: What brings you in today?<br>
> [2] Patient: I was at the beach walking along the rocks.<br>
> [3] My foot slipped and I cut my foot on the barnacles.

### GLM 5.3 High Thinking · teacher

> I am handing over this patient who presents with a foot injury sustained today. He reports that while walking along the rocks at the beach, his foot slipped and he cut it on the barnacles.

*Cited excerpts 1, 2, 3.*

### Qwen3.5-4B · base control

> The patient presented today following an incident at the beach where his foot slipped on rocks and was cut by barnacles.

*Cited excerpts 1, 2, 3.*

### Qwen3.5-4B · 3,000-pair SFT student

> The patient is being handed over following a cut to the foot sustained at the beach. The patient reports walking along the rocks at the beach, when the foot slipped and the foot was cut on the barnacles. The doctor asked what brought the patient in today, and the patient gave this account of the injury.

*Cited excerpts 1, 2, 3.*

## A wellness visit and a dated care plan

Generated for the study with MITRE Synthea v3.3.0. The input is a numbered selection from a simulated encounter. [Generation and attribution](../../study/narrative/sources/README.md) [Original source](https://github.com/synthetichealth/synthea/releases/tag/v3.3.0)

### Source note

> [1] Encounter date: 1985-07-10<br>
> [2] Type: wellness<br>
> [3] ENCOUNTER<br>
> [4] CONDITIONS:<br>
> [5] 1985-07-10 : Prediabetes<br>
> [6] CARE PLANS:<br>
> [7] 1985-07-10 : Diabetes self management plan<br>
> [8] Reason: Prediabetes<br>
> [9] Activity: Diabetic diet<br>
> [10] Activity: Exercise therapy<br>
> [11] CONTINUING<br>
> [12] CONDITIONS:<br>
> [13] 1982-08-27 : Past pregnancy history of miscarriage (situation)<br>
> [14] 1963-08-28 : Only received primary school education (finding)

### GLM 5.3 High Thinking · teacher

> I am handing over this patient following a wellness encounter on 10 July 1985, at which a new diagnosis of prediabetes was recorded. On the same date, a diabetes self-management plan was started for the prediabetes, with a diabetic diet and exercise therapy as the planned activities.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.*

> As continuing background, the record notes a past pregnancy history of miscarriage dating from 27 August 1982, and from 28 August 1963 a finding that the patient only received primary school education.

*Cited excerpts 11, 12, 13, 14.*

### Qwen3.5-4B · base control

The response ends before the JSON closes. Expand to inspect the complete export, including the repetitions and unfinished ending.

<details><summary>Show the original response</summary>

<pre>{&quot;paragraphs&quot;:[{&quot;text&quot;:&quot;On July 10, 1985, the patient presented for a wellness check and was diagnosed with prediabetes, for which a diabetes self-management plan was initiated involving a diabetic diet and exercise therapy.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11]},{&quot;text&quot;:&quot;The patient&#x27;s history includes a past pregnancy history of miscarriage from August 27, 1982, and she only received primary school education, which was recorded on August 28, 1963.&quot;,&quot;sources&quot;:[12,13,14]},{&quot;text&quot;:&quot;No other conditions, medications, or pending results were documented in this record.&quot;,&quot;sources&quot;:[4,11]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in this record.&quot;,&quot;sources&quot;:[1,2,3,4,5,6,7,8,9,10,11,12,13,14]},{&quot;text&quot;:&quot;No other findings, observations, or plans were documented in</pre>

</details>

### Qwen3.5-4B · 3,000-pair SFT student

> I am handing over this patient following a wellness encounter on 1985-07-10, at which prediabetes was recorded. A diabetes self management plan was started that same day for the prediabetes, and it is continuing. The plan includes a diabetic diet and exercise therapy.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11.*

> The record also lists continuing conditions from earlier dates: a past pregnancy history of miscarriage recorded on 1982-08-27, and a finding from 1963-08-28 that the patient only received primary school education.

*Cited excerpts 12, 13, 14.*

## A lab report for a possible gout flare

MedDeID English synthetic clinical corpus by Stig Hellemans, Tom Stroobants, Elyne Scheurwegs, Pieter Meysman, Philippe Jorens and Kris Laukens. Released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study masked identifying fields and numbered the excerpts. [Original source](https://huggingface.co/datasets/stighellemans/meddeid-english-synthetic-corpus/blob/ef7e791afe0485babbd15cfc8da4ede81c99577f/source/development.jsonl)

### Source note

> [1] Laboratory report<br>
> [2] Patient: [PATIENT]<br>
> [3] MRN: [ID]<br>
> [4] Requesting service: [HEALTHCARE FACILITY]<br>
> [5] Specimen: Serum, venepuncture<br>
> [6] Collected: 2018-12-06<br>
> [7] Clinical details: Acute joint pain with swelling and erythema; query gout flare.<br>
> [8] Current treatment: naproxen, colchicine.<br>
> [9] Results<br>
> [10] Urate: 0.49 mmol/L (0.18–0.48) — marginally high<br>
> [11] CRP: 68 mg/L (&lt;5) — raised<br>
> [12] Creatinine: 92 µmol/L (60–110)<br>
> [13] eGFR: 78 mL/min/1.73 m² (&gt;60)<br>
> [14] WCC: 11.8 ×10⁹/L (4.0–11.0) — mildly raised<br>
> [15] Neutrophils: 9.2 ×10⁹/L (2.0–7.5) — raised<br>
> [16] Interpretation: Hyperuricaemia with inflammatory marker and neutrophil elevation, compatible with the reported acute gout flare.<br>
> [17] Serum urate may be normal during an attack; repeat after clinical resolution if diagnostic uncertainty persists.<br>
> [18] Comment: Correlate with joint examination and response to treatment.<br>
> [19] Consider joint aspiration for crystal analysis if atypical presentation, diagnostic uncertainty or concern regarding septic arthritis.<br>
> [20] GP review in about 13 weeks.<br>
> [21] Validated by: [CAREGIVER]

### GLM 5.3 High Thinking · teacher

> I&#x27;m handing over this patient who presented with acute joint pain, swelling and erythema, with a query gout flare, currently being treated with naproxen and colchicine. A venous serum specimen was collected on 6 December 2018 and the laboratory report is back, validated by the validating caregiver. The urate came back at 0.49 mmol/L, marginally above the reference range of 0.18–0.48, and the CRP was raised at 68 mg/L against a reference of less than 5. The creatinine was 92 µmol/L within the normal range of 60–110, with an eGFR of 78 mL/min/1.73 m², also within the normal range of greater than 60. The white cell count was mildly raised at 11.8 ×10⁹/L with a reference range of 4.0–11.0, and neutrophils were raised at 9.2 ×10⁹/L against a reference of 2.0–7.5.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 21.*

> The laboratory&#x27;s interpretation is that these findings represent hyperuricaemia with inflammatory marker and neutrophil elevation, compatible with the reported acute gout flare. They note that serum urate may be normal during an attack, so it should be repeated after clinical resolution if diagnostic uncertainty persists. Their comment is to correlate the results with joint examination and response to treatment, and they recommend considering joint aspiration for crystal analysis if the presentation is atypical, if there is diagnostic uncertainty, or if there is concern regarding septic arthritis. A GP review is planned in about 13 weeks.

*Cited excerpts 16, 17, 18, 19, 20.*

### Qwen3.5-4B · base control

> The patient presented with acute joint pain, swelling, and erythema, with a clinical query of a gout flare while currently being treated with naproxen and colchicine. A serum venepuncture was performed on 2018-12-06 by the requesting healthcare facility, and the results show a urate level of 0.49 mmol/L which is marginally high, alongside a raised CRP of 68 mg/L, a mildly raised WCC of 11.8 ×10⁹/L, and raised neutrophils at 9.2 ×10⁹/L. Creatinine is 92 µmol/L and eGFR is 78 mL/min/1.73 m², both within normal limits. The laboratory interpretation notes that while these findings are compatible with the reported acute gout flare, serum urate may be normal during an attack and suggests repeating the test after clinical resolution if diagnostic uncertainty persists, while also recommending joint aspiration for crystal analysis if the presentation is atypical or there is concern for septic arthritis. The laboratory report was validated by the caregiver, and the plan includes a GP review in about 13 weeks.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21.*

### Qwen3.5-4B · 3,000-pair SFT student

> I am handing over a laboratory report on a serum specimen collected by venepuncture on 2018-12-06, requested by the healthcare facility for a patient whose clinical details record acute joint pain with swelling and erythema and a query gout flare, currently treated with naproxen and colchicine. The report&#x27;s interpretation is hyperuricaemia with inflammatory marker and neutrophil elevation, compatible with the reported acute gout flare, and it notes that serum urate may be normal during an attack, recommending a repeat after clinical resolution if diagnostic uncertainty persists. The report also advises correlating the results with joint examination and response to treatment, and considering joint aspiration for crystal analysis if the presentation is atypical, there is diagnostic uncertainty, or there is concern regarding septic arthritis. GP review is planned in about 13 weeks, and the report was validated by the caregiver.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21.*

> The results show a urate of 0.49 mmol/L (reference range 0.18–0.48), marginally high, and a CRP of 68 mg/L (&lt;5), which is raised. Creatinine is 92 µmol/L (60–110) and eGFR is 78 mL/min/1.73 m² (&gt;60). The WCC is 11.8 ×10⁹/L (4.0–11.0), mildly raised, and neutrophils are 9.2 ×10⁹/L (2.0–7.5), raised.

*Cited excerpts 10, 11, 12, 13, 14, 15.*

## A pediatric visit with family history

Synthetic Hospital v1.3 by Christine Park, Valerie Chen and Tim Dettmers. The study selected the recorded note text, removed the dated header and attending clinician name, and numbered the excerpts. [Dataset terms](https://github.com/sparkcpark/synthetic_hospital/blob/77cc57e9c595ce731bbdde4fabdcbd25a8458ae2/DATA_CARD.md) [Original source](https://github.com/sparkcpark/synthetic_hospital/releases/tag/v1.3)

### Source note

> [1] ENCOUNTER NOTE<br>
> [2] Department: Pediatrics<br>
> [3] Visit Type: outpatient<br>
> [4] CHIEF COMPLAINT:<br>
> [5] Routine physical examination; mother concerned about small firm lump beneath left nipple<br>
> [6] HISTORY OF PRESENT ILLNESS:<br>
> [7] The mother is concerned because the girl has developed a small, firm, non-tender lump beneath her left nipple over the past month.<br>
> [8] The patient has no pain, nipple discharge, or systemic symptoms.<br>
> [9] She has recently started developing pubic and axillary hair but has not yet had her first menstrual period.<br>
> [10] MEDICATIONS:<br>
> [11] Home Medications:<br>
> [12] - Multivitamin 1 tablet daily<br>
> [13] ALLERGIES:<br>
> [14] NKDA<br>
> [15] FAMILY HISTORY:<br>
> [16] - Mother: fibrocystic breast changes, menarche age 12<br>
> [17] - Maternal grandmother: type 2 diabetes mellitus<br>
> [18] - Father: hypertension<br>
> [19] - No family history of ovarian cancer, breast cancer, or endocrine disorders<br>
> [20] SOCIAL HISTORY:<br>
> [21] Smoking: Never.<br>
> [22] Alcohol: Never.<br>
> [23] Occupation: Student (7th grade).<br>
> [24] PHYSICAL EXAMINATION:<br>
> [25] On physical examination, she has a 2-cm mobile subareolar mass in the left breast and Tanner stage II breast and pubic hair development.<br>
> [26] The right breast is less developed.

### GLM 5.3 High Thinking · teacher

> This is an outpatient pediatric visit for a routine physical examination, with the added concern that the mother has noticed a small, firm, non-tender lump beneath the girl&#x27;s left nipple that has developed over the past month. The patient herself has no pain, nipple discharge, or systemic symptoms. She has recently started developing pubic and axillary hair but has not yet had her first menstrual period.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9.*

> Her only home medication is a multivitamin, one tablet daily, and she has no known drug allergies. Family history is notable for the mother having fibrocystic breast changes and reaching menarche at age 12, a maternal grandmother with type 2 diabetes mellitus, and a father with hypertension; there is no family history of ovarian cancer, breast cancer, or endocrine disorders. She is a 7th-grade student who has never smoked and never used alcohol.

*Cited excerpts 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.*

> On physical examination, she has a 2-cm mobile subareolar mass in the left breast with Tanner stage II breast and pubic hair development, and the right breast is less developed.

*Cited excerpts 24, 25, 26.*

### Qwen3.5-4B · base control

> This patient is a 7th-grade student presenting for a routine physical examination due to her mother&#x27;s concern over a small, firm, non-tender lump that has developed beneath her left nipple over the past month. The patient reports no pain, nipple discharge, or systemic symptoms, though she has recently begun developing pubic and axillary hair without having yet reached menarche. On physical examination, a 2-cm mobile subareolar mass was identified in the left breast, while the right breast is noted to be less developed; Tanner staging confirms stage II development for both breasts and pubic hair. She is currently taking one tablet of a multivitamin daily and has no known drug allergies. Her family history is significant for fibrocystic breast changes and menarche at age 12 in the mother, type 2 diabetes mellitus in the maternal grandmother, and hypertension in the father, with no history of ovarian, breast, or endocrine cancers in the family. The patient has never smoked or consumed alcohol.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26.*

### Qwen3.5-4B · 3,000-pair SFT student

> This is an outpatient pediatric encounter, a routine physical examination being handed over because the mother is concerned about a small, firm, non-tender lump beneath the girl&#x27;s left nipple that has developed over the past month. The patient reports no pain, nipple discharge, or systemic symptoms. She has recently started developing pubic and axillary hair but has not yet had her first menstrual period.

*Cited excerpts 1, 2, 3, 4, 5, 6, 7, 8, 9.*

> Her home medication is a multivitamin, one tablet daily, and she has no known drug allergies. Family history includes fibrocystic breast changes and menarche at age 12 in her mother, type 2 diabetes mellitus in her maternal grandmother, and hypertension in her father, with no family history of ovarian cancer, breast cancer, or endocrine disorders. She has never smoked, never used alcohol, and is a 7th-grade student.

*Cited excerpts 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23.*

> On physical examination, she has a 2-cm mobile subareolar mass in the left breast, with Tanner stage II breast and pubic hair development, and the right breast is less developed.

*Cited excerpts 24, 25, 26.*
