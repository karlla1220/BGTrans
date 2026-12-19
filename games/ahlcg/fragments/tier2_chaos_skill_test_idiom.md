---
name: tier2_chaos_skill_test_idiom
tier: 2
eligible_types: [rules, story]
priority: 125
description: Select when Arkham Horror text involves skill tests, revealing chaos tokens, difficulty/shroud modifiers, or pass/fail ("succeed by X", "fail by X") resolution clauses.
question_test: Does `source_text` involve a skill test?
question_token: Does `source_text` involve revealing, adding or removing chaos tokens? The symbols [skull], [cultist], [tablet], [elder_thing], [elder_sign], [auto_fail], [bless] and [curse] are chaos tokens.
question_margin: Does `source_text` depend on how much a skill test is passed or failed by?
---
### Arkham Horror — Skill Tests & Chaos Token Idioms
- Follow canonical Arkham Horror phrasing for skill tests (`능력 테스트`), chaos token revelation (`혼돈 토큰을 공개`), shroud/difficulty modifiers (`장막값`/`난이도`), and pass/fail margins.
- Keep token symbol placeholders (`[ICON_N]`) paired cleanly with their colon (`:`) or modifier effect exactly as formatted in official scenario reference cards.
