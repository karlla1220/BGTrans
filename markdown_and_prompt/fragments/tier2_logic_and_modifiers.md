---
name: tier2_logic_and_modifiers
tier: 2
eligible_types: [rules, story]
priority: 120
description: Select when the source text contains complex conditional chains (if/then/instead/unless), timing triggers (When/After/Forced), numeric modifiers (+X/-X), or multi-step sequence clauses ("then", "up to", "for each").
question: Is this true: the source text contains complex conditional chains (if/then/instead/unless), timing triggers (When/After/Forced), numeric modifiers (+X/-X), or multi-step sequence clauses ("then", "up to", "for each")?
---
### Logical Precision, Timing & Modifiers
- **Conditionals & Replacement Effects**: Distinguish strictly between standard conditionals (`if`), replacement effects (`instead`), and exception clauses (`unless`, `except`).
- **Sequencing (`then`)**: Preserve the exact causal and temporal boundary between pre-`then` (cost/prerequisite) and post-`then` (dependent effect) clauses.
- **Quantifiers & Bounds**: Translate bounds (`up to X`, `at least X`, `for each`, `additional`) unambiguously so minimum and maximum limits cannot be misread.
