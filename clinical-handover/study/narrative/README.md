# Narrative clinical handover experiment

This is a proposed Distil Labs text-generation task. GLM 5.3 Low Thinking (`zai.glm-5.3-low-thinking`) would write cited handover reports from numbered clinical notes. A base `Qwen3.5-4B` would learn to write those reports directly. Training and the matched base–student evaluation are pending. The previous cloud scores cover seven-section extraction. A [local six-note check](../../research-writeup/results/offline-narrative-smoke.json) describes the existing checkpoint under the narrative prompt. Clinical validity remains unmeasured.

The task description matches the app’s system prompt exactly. The model writes one to three paragraphs in a JSON envelope. Each paragraph carries the integer IDs of its supporting excerpts. The app displays the prose alongside those original excerpts. The three original, hand-authored examples are training seeds. [Distil task](job_description.json) · [Seed pairs](train.jsonl) · [App contract](../../offline/narrative.py)

## Prospective evaluation

1. Separate source-case families across training, development and test before labeling. Reserve the three seed families for training. Refine the prompt on development notes, then freeze the system prompt, rubric, held-out source text, excerpt numbering and reference reports.
2. Run the teacher, untouched base student and narrative-tuned student on the same frozen notes with the same prompt. Keep decoding settings matched where supported and record them. Save every response, including generation failures.
3. Check each response against the app’s paragraph structure, ID ranges and numerical grounding checks. Have a blinded reviewer or an independent judge read the numbered note first and verify each claim against its cited excerpts. Count critical errors, critical omissions and source-grounded passes per note. Report the denominators, paragraph evidence accuracy, and prose ratings separately. Identify whether an LLM or a clinician reviewed the outputs.
4. Report the paired change from base to tuned and the gap to the teacher. Show a source-supported error example and break down performance on medication status, attribution, negation, uncertainty and pending actions. Any improvement applies to writing handovers from supplied notes. General medical reasoning and clinical decision support would require their own evaluations.
