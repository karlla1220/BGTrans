---
name: tier1_markup_mirroring
tier: 1
trigger: has_html_tags
priority: 35
description: Rules for preserving inline HTML/XML tags found in the source
---
### Markup & Tag Mirroring
- The source text contains inline markup tags: {{detected_html_tags}}.
- Each tagged span in {{lang_tgt_name}} must cover the same meaning as the corresponding tagged span in the source: nothing moves into or out of a tag's scope.
- Text that is plain in the source stays plain: do not add emphasis tags to words the source leaves untagged (e.g. keyword lines such as `Elusive. Hunter.`), even if Translation Memory or habit would bold them.
- Inline tags (`<b>`, `<i>`, …): count may follow {{lang_tgt_name}} grammar; if word order requires it, split one tagged span into several or merge several into one.
- Line break tags (`<br>`) keep the source's positions and count.
- Do NOT invent tag types that do not exist in the source text, do NOT drop a source tag type, and do NOT convert one tag into another.
