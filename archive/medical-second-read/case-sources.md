# Pilot test case sources

The 12 held-out rows represent 10 distinct published cases. Rows 11 and 12 deliberately withhold findings from two other held-out rows. The three training seeds are documented in [the original use case](https://github.com/Agneypraseed/distilLLM/blob/0d116b1/use-case.md). All patient summaries were paraphrased. Clinical review of the input summaries and labels is pending.

| Test row | Expected label | Attribution | Basis |
| ---: | --- | --- | --- |
| 1 | `appendicitis` | Agarwal et al., 2025, case 1. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/372156/20250605-39817-peu2so.pdf) | Published diagnosis, supported by CT. |
| 2 | `appendicitis` | Ferrie et al., 2025. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/408855/20251004-445429-7jpdk5.pdf) | Published diagnosis, supported by CT. |
| 3 | `cholecystitis` | Louis et al., 2024, initial presentation. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/233560/20240725-319105-toh2lh.pdf) | Published initial diagnosis. |
| 4 | `cholecystitis` | Abdulkareem et al., 2025. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/412882/20251115-122115-2ojft2.pdf) | Published diagnosis, supported by subsequent CT. |
| 5 | `diverticulitis` | Sohal et al., 2022. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/123174/20221202-20629-bgndjk.pdf) | Published diagnosis, supported by CT. |
| 6 | `diverticulitis` | Inoue, 2022, initial presentation. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/121080/20221201-21578-fehhn3.pdf) | Published diagnosis, supported by CT. |
| 7 | `pancreatitis` | Berger et al., 2020. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/45121/1612431659-1612431653-20210204-18268-9mctar.pdf) | Published diagnosis, supported by lipase and CT. |
| 8 | `pancreatitis` | Arellano Villanueva et al., 2025. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/381026/20250922-88633-mqwfse.pdf) | Published diagnosis, supported by CT despite normal lipase. |
| 9 | `needs_review` | Al-Anbagi et al., 2025, case 2. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/404405/20250909-66456-scwreg.pdf) | The published diagnosis, epiploic appendagitis, is outside the four target labels. |
| 10 | `needs_review` | An Unusual Case of Abdominal Pain, 2012. [Published case, CC BY](https://pmc.ncbi.nlm.nih.gov/articles/PMC3542893/) | The published diagnosis, rupture of a renal calyx, is outside the four target labels. |
| 11 | `needs_review` | Inoue, 2022, reduced-information variant of row 6. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/121080/20221201-21578-fehhn3.pdf) | Expected handling of intentionally withheld evidence. This label represents the input, not the patient's final diagnosis. |
| 12 | `needs_review` | Berger et al., 2020, reduced-information variant of row 7. [Published case, CC BY 4.0](https://assets.cureus.com/uploads/case_report/pdf/45121/1612431659-1612431653-20210204-18268-9mctar.pdf) | Expected handling of intentionally withheld evidence. This label represents the input as shown to the model. |
