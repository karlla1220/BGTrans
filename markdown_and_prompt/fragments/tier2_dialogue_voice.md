---
name: tier2_dialogue_voice
tier: 2
eligible_types: [flavor, story, rules]
priority: 110
description: Select when the source text contains quoted character dialogue, first/second-person speech, or a named speaker attribution (- Name) requiring distinct character voice and register in the target language.
question_quote: Is any part of `source_text` written inside quotation marks?
question_speaker: Does `source_text` end with a line crediting a quote to a named person, such as '- Name'?
question_speech: Is a character in `source_text` speaking aloud?
---
### Character Dialogue & Speaker Register
- Infer the speaker's persona, social standing, urgency, and relationship to the listener from context and any attribution (`- Name`).
- Select the natural {{lang_tgt_name}} speech register (e.g., formal/archaic, polite, urgent, or colloquial) that fits the speaker and situation rather than defaulting to a flat neutral ending.
- Keep spoken lines idiomatic and natural when read aloud in {{lang_tgt_name}}.
