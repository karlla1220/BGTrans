"""Loader and registry for 2-Tier prompt fragments and game profiles."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.games import DEFAULT_GAME, game_dir
from src.translation.prompt.features import SourceFeatures

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)
_TEMPLATE_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


@dataclass(slots=True)
class GameProfile:
    """Game-specific metadata injected into Core and Fragment templates."""

    game_id: str = DEFAULT_GAME
    game_name: str = "Arkham Horror: The Card Game"
    genre_tone: str = "1920s Lovecraftian cosmic horror & investigative mystery"
    default_register: str = (
        "formal, weighty, and atmospheric prose for narrative/flavor; "
        "dry, unambiguous rules register for mechanics"
    )
    # 대상 언어별 문체 규칙. 있으면 그 언어에서 `default_register` 대신 쓴다(`register_for`)
    register_by_lang: dict[str, str] = field(default_factory=dict)
    # 용어 종류별로 번역을 나누는 항목 메타데이터 키(좁은 범위부터). 없는 종류는 게임 전체에서 하나다.
    # 예: {"proper_noun": ["encounter_code", "pack_code"]}. 지금은 고유명사만 나눌 수 있다(특성·키워드는 게임 공통)
    term_scope: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def register_for(self, lang_tgt: str) -> str:
        return self.register_by_lang.get(lang_tgt, self.default_register)

    @classmethod
    def load(cls, templates_dir: Path, game_id: str = DEFAULT_GAME) -> GameProfile:
        profile_path = game_dir(game_id) / "profile.json"
        if not profile_path.exists():
            return cls(game_id=game_id)
        data = json.loads(profile_path.read_text(encoding="utf-8"))
        return cls(
            game_id=str(data.get("game_id", game_id)),
            game_name=str(data.get("game_name", cls.game_name)),
            genre_tone=str(data.get("genre_tone", cls.genre_tone)),
            default_register=str(data.get("default_register", cls.default_register)),
            register_by_lang={
                str(k): str(v) for k, v in (data.get("register_by_lang") or {}).items()
            },
            term_scope=_term_scope(data.get("term_scope") or {}, profile_path),
        )


SCOPABLE_TERMS = frozenset({"proper_noun"})


def _term_scope(raw: dict, path: Path) -> dict[str, tuple[str, ...]]:
    unknown = sorted(set(raw) - SCOPABLE_TERMS)
    if unknown:
        raise ValueError(f"{path}: term_scope는 {sorted(SCOPABLE_TERMS)}만 나눌 수 있다: {unknown}")
    return {k: tuple(str(x) for x in v) for k, v in raw.items()}


@dataclass(slots=True)
class PromptFragment:
    """Single modular prompt fragment parsed from markdown with YAML frontmatter."""

    name: str
    tier: int
    body: str
    trigger: str | None = None
    eligible_types: list[str] = field(default_factory=list)
    requires_rag: list[str] = field(default_factory=list)
    priority: int = 100
    description: str = ""
    # Tier 2: 조각을 켤지 정하는 Decision 2 질문(머리말 `question`, `question_<id>`). 하나라도 예면 켠다
    questions: dict[str, str] = field(default_factory=dict)

    def render(self, variables: dict[str, Any]) -> str:
        """Render {{variable}} placeholders in fragment body."""
        return render_template_vars(self.body, variables)


def render_template_vars(template_text: str, variables: dict[str, Any]) -> str:
    """Replace {{var}} placeholders with string values from variables."""

    def _repl(match: re.Match[str]) -> str:
        key = match.group(1)
        val = variables.get(key)
        return str(val) if val is not None else match.group(0)

    return _TEMPLATE_VAR_RE.sub(_repl, template_text).strip()


def _parse_list_value(raw_val: str) -> list[str]:
    stripped = raw_val.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        inner = stripped[1:-1]
        return [item.strip().strip("'\"") for item in inner.split(",") if item.strip()]
    return [stripped.strip("'\"")] if stripped else []


def parse_fragment_file(path: Path) -> PromptFragment:
    """Parse a markdown file with `---` frontmatter into a PromptFragment."""
    raw = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return PromptFragment(name=path.stem, tier=1, body=raw.strip())

    fm_block, body = match.group(1), match.group(2).strip()
    meta: dict[str, Any] = {}
    for line in fm_block.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip()
        val = val.strip()
        if key == "question" or key.startswith("question_"):
            meta.setdefault("questions", {})[key] = val
        elif key in {"eligible_types", "requires_rag"}:
            meta[key] = _parse_list_value(val)
        elif key in {"tier", "priority"}:
            try:
                meta[key] = int(val)
            except ValueError:
                pass
        else:
            meta[key] = val.strip("'\"")

    return PromptFragment(
        name=str(meta.get("name", path.stem)),
        tier=int(meta.get("tier", 1)),
        body=body,
        trigger=meta.get("trigger"),
        eligible_types=meta.get("eligible_types", []),
        requires_rag=meta.get("requires_rag", []),
        priority=int(meta.get("priority", 100)),
        description=str(meta.get("description", "")),
        questions=meta.get("questions", {}),
    )


class FragmentRegistry:
    """Registry holding Tier 1 and Tier 2 fragments (with game-level overrides)."""

    def __init__(self, templates_dir: Path, game_id: str = DEFAULT_GAME) -> None:
        self.templates_dir = Path(templates_dir)
        self.game_id = game_id
        self.profile = GameProfile.load(self.templates_dir, game_id=game_id)
        self._fragments: dict[str, PromptFragment] = {}
        self._load_all()

    def _load_all(self) -> None:
        base_frag_dir = self.templates_dir / "fragments"
        if base_frag_dir.is_dir():
            for md_file in sorted(base_frag_dir.glob("*.md")):
                if md_file.name.lower() == "readme.md":
                    continue
                frag = parse_fragment_file(md_file)
                self._fragments[frag.name] = frag

        game_frag_dir = game_dir(self.game_id) / "fragments"
        if game_frag_dir.is_dir():
            for md_file in sorted(game_frag_dir.glob("*.md")):
                if md_file.name.lower() == "readme.md":
                    continue
                frag = parse_fragment_file(md_file)
                self._fragments[frag.name] = frag

    def get(self, name: str) -> PromptFragment | None:
        return self._fragments.get(name)

    def select_tier1(self, features: SourceFeatures) -> list[PromptFragment]:
        """Return all Tier 1 fragments whose deterministic trigger is active on `features`."""
        active: list[PromptFragment] = []
        for frag in self._fragments.values():
            if frag.tier != 1 or not frag.trigger:
                continue
            if getattr(features, frag.trigger, False):
                active.append(frag)
        return sorted(active, key=lambda f: (f.priority, f.name))

    def candidate_tier2(self, features: SourceFeatures) -> list[PromptFragment]:
        """Return Tier 2 fragments eligible for `features.normalized_type` and available RAG."""
        candidates: list[PromptFragment] = []
        for frag in self._fragments.values():
            if frag.tier != 2:
                continue
            if frag.eligible_types and features.normalized_type not in frag.eligible_types:
                continue
            if "p1" in frag.requires_rag and not features.has_rag_p1:
                continue
            if "tm" in frag.requires_rag and not features.has_rag_p2_tm:
                continue
            if "nouns" in frag.requires_rag and not features.has_rag_p3_nouns:
                continue
            candidates.append(frag)
        return sorted(candidates, key=lambda f: (f.priority, f.name))

    def resolve_tier2(
        self,
        selected_names: list[str],
        features: SourceFeatures,
    ) -> list[PromptFragment]:
        """Resolve validated Tier 2 fragment names in priority order."""
        allowed = {f.name: f for f in self.candidate_tier2(features)}
        resolved = [allowed[name] for name in selected_names if name in allowed]
        return sorted(resolved, key=lambda f: (f.priority, f.name))
