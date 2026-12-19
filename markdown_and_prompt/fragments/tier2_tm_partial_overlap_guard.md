---
name: tier2_tm_partial_overlap_guard
tier: 2
eligible_types: [rules, flavor, story, other]
requires_rag: [tm]
priority: 150
description: Select when Priority 2 Translation Memory (TM) entries are similar in structure to the source text but differ in numbers, icons, targets, conditions, or negations.
question: Is this true: Priority 2 Translation Memory (TM) entries are similar in structure to the source text but differ in numbers, icons, targets, conditions, or negations?
---
### Translation Memory Partial-Overlap Guard
- The Priority 2 Translation Memory examples share sentence patterns with the source text, but **differ in specific numbers, icons, targets, or conditions**.
- Reuse the sentence skeleton and terminology from the TM entry, but **verify every number, icon token, target restriction, and negation against the current source text** so no stale details from the TM example leak into your translation.
