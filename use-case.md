# Offline diagnostic second read for adult abdominal pain

## Use case

A clinician reviewing an adult with acute abdominal pain can ask for a second read of the available findings. The hackathon prototype will demonstrate that workflow offline using retrospective published cases. Acute abdominal pain is the proposed starting scope. [Clinical decision-making study by Hager et al.](https://doi.org/10.1038/s41591-024-03097-1)

- **Input** is a short summary of symptoms and examination findings, plus any available lab values and descriptive imaging findings. Keep the documented diagnosis, imaging impression, and later outcomes out of the input.
- **Output** is exactly one of `appendicitis`, `cholecystitis`, `diverticulitis`, `pancreatitis`, or `needs_review`. Use `needs_review` when the available findings do not support a single in-scope label or point outside the four conditions.
- **Reference label** comes from the documented diagnosis. A clinician's review is needed to establish whether the information at the chosen point in the case supports that label or warrants `needs_review`.
- **Evaluation** uses held-out cases, per-label accuracy, and the rate of specific labels on cases marked `needs_review`. Keep variants of one case in the same split. A costly mistake is giving a specific label when the information is incomplete or suggests a different condition.

## Three published seed examples

These are paraphrased case reports with the diagnostic conclusions omitted from the inputs. Source links and reference diagnoses are kept with the dataset metadata. The labels below match the published diagnoses and remain provisional until clinical review of the inputs.

| Input | Expected output | Source |
| --- | --- | --- |
| A 36-year-old man had three days of pain that began near his navel and moved to the right lower abdomen. He reported poor appetite, nausea, and vomiting. Examination found an elevated temperature and right lower abdominal tenderness with rebound. His white cell count was elevated. Ultrasound showed an abnormal appendix with adjacent cecal thickening and a little nearby fluid. | `appendicitis` | Alsaud et al., 2023. Surgery and histopathology confirmed the diagnosis. [Cureus, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/206468/20231231-3566-pzxsmr.pdf) |
| A 79-year-old man with diabetes reported a week of worsening right upper abdominal pain with nausea and vomiting. He was afebrile, with marked right upper abdominal tenderness. His white cell count was 23.7 × 10⁹/L and CRP was 148 mg/L. CT showed a mildly distended gallbladder, small calcified stones, and fluid between the gallbladder and the duodenum. | `cholecystitis` | Chaudhry et al., 2011. Surgery later found gangrenous cholecystitis. [Journal of Medical Case Reports](https://link.springer.com/article/10.1186/1752-1947-5-199) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| A 59-year-old man with acute right lower abdominal pain had tenderness and rebound in that area. He was afebrile with a white cell count of 9.3 × 10⁹/L. Contrast CT showed colonic diverticula, wall thickening and surrounding fat inflammation in the ascending colon, and an appendix without inflammatory changes. | `diverticulitis` | Papatriantafyllou et al., 2023. The diagnosis was documented after CT. [Cureus, CC BY 4.0](https://www.cureus.com/articles/148012-right-sided-diverticulitis-a-rare-cause-of-right-sided-abdominal-pain.pdf) |

## Data and hardware

- For the hackathon, start with published reports that explicitly allow reuse. Include source attribution. Case reports tend to highlight unusual presentations, so performance on them has limited relevance to routine emergency-department cases.
- A larger benchmark for this workflow is MIMIC-IV-Ext Clinical Decision Making. It contains 2,400 real cases across the four target conditions and requires credentialed access. Consider it for local evaluation once the team has access. Its cloud data-handling terms require separate verification before any third-party use. [PhysioNet dataset](https://physionet.org/content/mimic-iv-ext-cdm/1.1/) · [PhysioNet data-use guidance](https://www.physionet.org/news/post/llm-responsible-use/)
- Demo hardware is a Windows laptop with an AMD Ryzen 5 5500U, 6 cores, 12 logical processors, and 16 GB RAM. The first benchmark candidate is 4-bit Qwen3.5-2B with CPU inference in llama.cpp. Model speed remains unmeasured.
- Before paid jobs, record the budget. Before scoring, add pancreatitis, incomplete, and out-of-scope cases and review the labels.
