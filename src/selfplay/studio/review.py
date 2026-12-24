"""Fast local editorial checks on prose. Never execute code or contact a model here.

Look for concrete disagreements, surface omissions as questions, and let the author
resolve them in the Markdown itself. These are hints, not a proof of consistency.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
_NUMBER = r"(?:[0-9]{1,3}|" + "|".join(_WORDS) + ")"
_SIZE = re.compile(rf"\b({_NUMBER})[\s-]*(?:x|\u00d7|by)[\s-]*({_NUMBER})\b", re.I)
_AXIS = r"(?:rows?|columns?|(?:(?:cells?|squares?|spaces?)\s+)?(?:wide|high|tall))"
_AXES = re.compile(
    rf"\b(?:board|grid)(?:\s+(?:size|with|has|is|of|measures))?\s*[:=]?\s*"
    rf"({_NUMBER})\s+({_AXIS})\s*(?:,|and|by)\s*"
    rf"({_NUMBER})\s+({_AXIS})\b",
    re.I,
)
_BOARD_PREFIX = re.compile(
    r"\b(?:board|grid|size)(?:\s+(?:size|is|of|measures?|measuring|"
    r"must be|should be|an?|empty)){0,4}\s*[:=]?\s*$",
    re.I,
)
_NO_MOVES = re.compile(
    r"\b(?:no (?:more |legal |valid )*(?:moves?|actions?)|cannot move|can['\u2019]t move)\b", re.I
)
_SIDE = (
    r"(?:black|white|blue|red|yellow|orange|green|gold|silver|x|o|dark|light|"
    r"bronze|copper|indigo|violet|purple|grey|gray|pink|teal|amber|ivory|crimson|"
    r"north|south|east|west|player\s*(?:[012ab]|one|two)|p[012]|first player|second player)"
)
_STARTS = re.compile(
    rf"\b(?:({_SIDE})\s+(?:always\s+)?(?:(?:starts?|begins?)(?!\s+(?:with|on|at|in)\b)|"
    rf"(?:(?:will |must )?(?:go|move|play)|goes|moves|plays)\s+first|takes? the first turn)"
    rf"|(?:starting with|(?:first move|first player|starting player)\s*[:=])\s*({_SIDE}))\b",
    re.I,
)
_ALIAS = re.compile(rf"\b({_SIDE})\s+(?:is|plays as)\s+({_SIDE})\b", re.I)
_GOAL = re.compile(
    rf"\b({_NUMBER})[\s-]+(?:pieces?[\s-]+|stones?[\s-]+|counters?[\s-]+)?"
    r"in[\s-]+a[\s-]+(?:row|line)\b",
    re.I,
)
# A reply to “How many in a row?” often contains only the number.
# Limit shorthand to that field so setup counts and score targets stay separate.
_GOAL_RULING = re.compile(
    rf"(?:(?:a )?line of )?([-\u2212]?)({_NUMBER})(?: (?:pieces?|stones?|counters?))?[.!]?", re.I
)
_IF_GOAL = re.compile(
    rf"(?:[-*]\s+)?(?:(?:a player wins|you win) )?if (?:a player|you|they) "
    rf"(?:gets?|makes?|forms?|has|have) +{_GOAL.pattern}(?:,? *(?:you|they) win)?[.!]?",
    re.I,
)
_MOVE_COUNT = re.compile(
    r"\b(?:place|places|placing|play|plays|put|puts|drop|drops|dropping)\s+"
    r"(?:exactly\s+)?(a|one|two|three|[1-9])"
    r"\s+(?:disc|disk|token|piece|stone|counter|tile|mark)s?\b",
    re.I,
)
_RULE = re.compile(r"^(?:[-*]\s+)?(?:\*\*([^*\n]{1,70})\*\*|([^*:\n—]{1,70}?))\s*(?:—|:)\s*(\S.*)$")
_BLOCKING = {"conflict", "scope"}
_ALTERNATIVE = re.compile(r",\s*not\s+|\s+rather than\s+", re.I)
_PRIVATE = re.compile(
    r"\b(?:plays? with|uses?|has|have|receives?|hold[sd]?|dealt|given|draws?)\s+"
    r"(?:(?:an?|one|two|their|your|own)\s+){0,2}(?:secret|private|hidden)\s+"
    r"(?:objectives?|goals?|roles?|cards?|hands?|information|targets?|missions?)\b",
    re.I,
)
_SCOPE = re.compile(
    r"\b(?:[3-9]|three|four|five|six|seven|eight|nine)[ -]+players?\b|"
    r"^(?:[-*]\s*)?(?:number of )?players\s*[:=]\s*(?:[3-9]|[1-9]\d+)\.?$|"
    r"\b(?:rolls?|rolling)\s+(?:a |the |two )?(?:die|dice)\b|"
    r"\b(?:flip(?:s|ping)?|toss(?:es|ing)?) (?:a |the )?coin\b|"
    r"\b(?:hidden hands?|secret (?:moves?|actions?)|(?:moves?|actions?) secretly)\b",
    re.I,
)


# Treat a covered but publicly known piece differently from a secret choice.
# Conservative English patterns only. Never infer a blocker from a game name.
_FORMATS = {
    "simultaneous": (
        r"\b(?:both players|players|both sides) (?:must )?(?:simultaneously "
        r"(?:choose|select|pick|move|act|play|commit|bid|reveal)|(?:choose|select|pick|move|act|play|"
        r"commit|bid|reveal)\b[^.;]{0,50}\b(?:simultaneously|at the same time))\b|"
        r"\bsimultaneous (?:turns|moves|bids|decisions)\b",
        "Studio needs one player to choose at a time. In what order are choices revealed?",
    ),
    "chance": (
        r"\b(?:shuffle[sd]? (?:the |a |all )?(?:deck|cards|tiles)|(?:shuffled|random) "
        r"(?:deck|draw|die roll|event|outcome|setup|starting (?:player|position))|"
        r"(?:draw|draws|pick|picks|select|selects|place|places|choose|chooses) (?:a |one |the )?"
        r"random (?:card|tile|piece|cell|square|token|player)|"
        r"(?:draw|pick|choose|select|place)\w* [^.;]{1,40}\bat random|"
        r"randomly (?:select|place|choose|draw|assign|deal|distribute)\w*|"
        r"(?:roll|rolls|rolling) (?:a |one |two |the )?(?:d\d+|\d+d\d+|six-sided die))\b",
        "Studio needs deterministic play. What fixed rule replaces the draw or roll?",
    ),
    "private": (
        r"\b(?:fog of war|hidden information|private hands?|secret objectives?|"
        r"(?:keep|keeps|hide|hides) (?:their |your |the )?(?:hands?|cards?|pieces?) "
        r"(?:hidden|secret|private)|"
        r"(?:secretly|privately) (?:choose|select|pick|bid|move|place|commit)\w*|"
        r"(?:only (?:you|the owner|its owner|the holder) can (?:see|know))|"
        r"(?:hidden|concealed) from (?:your |the |their )?(?:opponent|other player))\b",
        "Studio needs both players to know the full state. Which information will be public?",
    ),
    "players": (
        r"\b(?:[1-9]\d+|ten|eleven|twelve)[ -]+players\b|"
        r"^(?:[-*] )?(?:number of )?players\s*[:=]\s*(?:1|one|zero|0)\.?$|"
        r"\b(?:single[- ]player|one[- ]player|cooperative|co-operative|non-zero-sum) game\b|"
        r"\bboth players (?:win|lose) together\b",
        "Studio needs two opposing players with a win, loss or draw. How should the contest work?",
    ),
    "decisions": (
        r"\b(?:requires?|must (?:last|play)|minimum(?: of)?|at least|exactly)\s+"
        r"(?:51[3-9]|5[2-9]\d|[6-9]\d\d|[1-9]\d{3,})\s+(?:turns|decisions)\b",
        "Studio allows 512 decisions. What shorter limit and ending rule should it use?",
    ),
    "continuous": (
        r"\b(?:in real time|real[- ]time (?:game|play|movement)|"
        r"(?:any|arbitrary) (?:real number|continuous position)|"
        r"infinite (?:board|grid)|unbounded (?:board|grid))\b",
        "Studio needs a finite board and discrete turns. What limits should it use?",
    ),
}
_FORMATS = {k: (re.compile(pattern, re.I), message) for k, (pattern, message) in _FORMATS.items()}
_NEGATED = re.compile(
    r"\b(?:never|no|none|without|not|neither|cannot|avoid|forbidden|instead of|unlike|"
    r"optional|example|variant|except)\b|n['\u2019]t\b",
    re.I,
)


def _format_issue(sentence):
    for key, (pattern, _) in _FORMATS.items():
        match = pattern.search(sentence)
        if not match:
            continue
        prefix = re.split(r"\b(?:but|however)\b", sentence[: match.start()], flags=re.I)[-1]
        rest = sentence[match.end() :]
        if _NEGATED.search(prefix) or re.match(
            r"\s+(?:(?:is|are) )?(?:not|never|forbidden|disallowed|disabled|optional)\b", rest, re.I
        ):
            continue
        if re.search(r"\bif\b", prefix, re.I) and "," not in prefix:
            continue
        return key
    return None


def _guidance(rows, counts):
    text = " ".join(line.lower() for _, line, _ in rows)
    hints = []
    if any(n > 1 for n in counts) or re.search(
        r"\b(?:place|play|move)s? (?:two|three|[2-9]) (?:pieces|stones|counters|tiles|discs)\b|"
        r"\b(?:two|three|[2-9]) (?:actions|plays|decisions|moves|placements) "
        r"(?:on |each |per |in )?"
        r"(?:(?:one|a|each) )?turn|"
        r"\b(?:move|select|choose|pick|place|slide)\w* [^.]{0,65}"
        r"\bthen (?:move|select|choose|pick|place|slide|rotate|block|remove)\w*\b",
        text,
    ):
        hints.append(
            dict(
                key="sequence",
                title="Several choices per turn",
                detail="Keep the same player and turn until the last choice. A wide turn can "
                "leave preview search shallow. Check engine fit before judging the score.",
            )
        )
    if re.search(
        r"\b(?:stack(?:s|ed|ing|able)?|nesting|uncover\w*|"
        r"cover(?:s|ed|ing)? (?:a |the )?smaller)\b",
        text,
    ):
        hints.append(
            dict(
                key="stacks",
                title="Public stacks",
                detail="Use up to eight increasing sizes per space. Both players must know "
                "the covered pieces. Specify what happens when a piece is lifted.",
            )
        )
    if re.search(
        r"\b(?:hex(?:es|agonal|agons?)?|triangular|triangle board|graph|irregular|"
        r"portals?|wraps? around|toroidal|cylindrical|isometric|3d|cubes?|custom animations?)\b",
        text,
    ):
        hints.append(
            dict(
                key="layout",
                title="Board display",
                detail="Custom games use a grid with optional gaps or concentric rings. "
                "Other connections can work in the rules. Check the projection in Try the rules.",
            )
        )
    return hints


class NeedsRulingError(ValueError):
    def __init__(self, review: dict):
        self.review = review
        super().__init__(review["questions"][0]["question"])


def _number(word):
    word = word.lower()
    return int(word) if word.isdigit() else _WORDS.index(word)


def _horizontal(axis):
    return axis.lower().endswith(("wide", "column", "columns"))


def _side(name):
    who = name.strip().title()
    match = re.fullmatch(r"(?:player\s*|p)(one|two|[012])", who, re.I)
    if match:
        return f"Player {_number(match[1])}"
    return {"First Player": "Player 1", "Second Player": "Player 2"}.get(who, who)


_FIELD = re.compile(
    r"^#{2,6}\s+(board(?: size| and setup)?|first move|starting player|first player|winning line|"
    r"win condition|goal|players)(?:\s*[:\u2014]\s*(.*))?$",
    re.I,
)


def _field_value(field, line):
    """Expand only an unambiguous shorthand. Evidence still quotes the source line."""
    if not field:
        return line
    value = line.removeprefix("- ").strip().removesuffix(".")
    if field in ("board", "board size", "board and setup"):
        # The downloadable template groups board dimensions and setup together.
        size = rf"(?:empty\s+)?{_SIZE.pattern}(?:,?\s+(?:starts? )?empty)?"
        if re.fullmatch(size, value, re.I):
            return "Board " + value
    if field in ("first move", "starting player", "first player") and re.fullmatch(
        _SIDE, value, re.I
    ):
        return "First move: " + value
    if field == "players" and re.fullmatch(_NUMBER, value, re.I):
        return f"Players: {_number(value)}"
    if field in ("winning line", "win condition", "goal") and _GOAL.fullmatch(value):
        return value + " wins."
    if field == "winning line" and (match := _GOAL_RULING.fullmatch(value)) and not match[1]:
        return match[2] + " in a row wins."
    return line


def _lines(text):
    """Keep actual editor line numbers. Ignore examples in code and empty section headings."""
    fence = None
    rulings = False
    comment = False
    variant = None
    field = ""
    for index, raw in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        line = raw.strip()
        if not comment and line.startswith(("\x60\x60\x60", "~~~")):
            if not fence or line.startswith(fence):
                fence = line[:3] if not fence else None
            continue
        if fence:
            continue
        if comment:
            _, end, line = line.partition("-->")
            comment = not end
        if "<!--" in line:
            parts = []
            while "<!--" in line:
                prefix, _, tail = line.partition("<!--")
                parts.append(prefix)
                _, close, line = tail.partition("-->")
                comment = not close
            line = " ".join([*parts, line])
        line = line.strip()
        if not line or line.startswith(">"):
            continue
        if line.startswith("#"):
            depth = len(line) - len(line.lstrip("#"))
            if variant and depth <= variant:
                variant = None
            if not variant and re.match(r"^#{2,6}\s+optional variants?\b", line, re.I):
                variant = depth
            rulings = line.casefold() == "## confirmed rules"
            heading = _FIELD.fullmatch(line)
            field = heading[1].casefold() if heading else ""
            if not heading or not heading[2]:
                continue
            line = heading[2]
        if variant:
            continue
        rule = _RULE.match(line) if rulings else None
        if rule:
            yield index, rule[3], (rule[1] or rule[2]).strip().casefold()
        elif not rulings:
            yield index, _field_value(field, re.sub(r"[*_]", "", line).strip()), ""


@dataclass(frozen=True)
class Fact:
    value: object
    line: int
    ruling: str
    named_axes: bool = False


def _evidence(lines, numbers):
    result = []
    for line in dict.fromkeys(numbers):
        value = lines[line - 1].strip()
        result.append(dict(line=line, text=value[:220] + ("…" if len(value) > 220 else "")))
        if len(result) == 4:
            break
    return result


def _facts(lines):
    facts = defaultdict(list)
    for index, line, ruling in lines:
        for sentence in re.split(r"(?<=[.!?;])\s+", line):
            # Negative examples and explicit exceptions are not competing rules.
            sentence = _ALTERNATIVE.split(sentence, maxsplit=1)[0]
            if issue := _format_issue(sentence):
                facts["scope"].append(Fact(issue, index, ruling))
            # "The opponent never sees it" still requires hidden information.
            hidden = _PRIVATE.search(sentence)
            if hidden and not re.search(
                r"\b(?:no|nobody|none|neither|never|not|without|optional|example|variant|if)\b|n['\u2019]t\b",
                sentence[: hidden.start()],
                re.I,
            ):
                facts["scope"].append(Fact(True, index, ruling))
            if re.search(
                r"\b(?:variant|example|except|unless|instead|optional|rematch|not|never)\b"
                r"|(?:does|do|is|wo)n['\u2019]t\b",
                sentence,
                re.I,
            ):
                continue
            if (ruling == "no legal moves" or _NO_MOVES.search(sentence)) and not re.search(
                r"\b(?:both|neither|second|after)\b", sentence, re.I
            ):
                for outcome, rule in [
                    (r"\b(?:loses?|loss)\b", "The player with no legal moves loses."),
                    (r"\b(?:pass|passes|skip|skips)\b", "A player with no legal moves must pass."),
                    (r"\b(?:draws?|drawn|tie)\b", "No legal moves ends the game in a draw."),
                ]:
                    if re.search(outcome, sentence, re.I):
                        facts["ending"].append(Fact(rule, index, ruling))
            # A conditional can describe the win itself. Don't generalize
            # conditional exceptions such as "if the line is diagonal".
            if re.search(r"\bif\b", sentence, re.I):
                # "If the board fills, flip a coin" still requires chance.
                # Match direct instructions only, never hypothetical conditions.
                action = re.sub(
                    r"^(?:[-*]\s*)?(?:if\s+[^,]+,\s*(?:then\s+)?)?", "", sentence, flags=re.I
                )
                if re.match(r"(?:roll|toss|flip)\b", action, re.I) and _SCOPE.match(action):
                    facts["scope"].append(Fact(True, index, ruling))
                m = _IF_GOAL.fullmatch(sentence)
                if m and re.search(r"\bwins?\b", sentence, re.I):
                    facts["goal"].append(Fact(_number(m[1]), index, ruling))
                continue
            board = "Board: " + sentence if ruling == "board size" else sentence
            for m in _AXES.finditer(board):
                if _horizontal(m[2]) != _horizontal(m[4]):
                    axes = (_number(m[1]), _number(m[3]))
                    if not _horizontal(m[2]):
                        axes = axes[::-1]
                    facts["board"].append(Fact(axes, index, ruling, named_axes=True))
            previous_size = None
            for position, m in enumerate(_SIZE.finditer(sentence)):
                before = sentence[max(0, m.start() - 48) : m.start()]
                after = sentence[m.end() : m.end() + 32]
                # "A 5x5 board with a 2x2 square" only declares one board.
                if (
                    (ruling == "board size" and position == 0)
                    or _BOARD_PREFIX.search(before)
                    or (
                        previous_size is not None
                        and sentence[previous_size : m.start()].strip().casefold() == "or"
                    )
                    or re.match(
                        r"\s+(?:(?:square|hex|rectangular|playing|cell)\s+)?(?:board|grid)\b",
                        after,
                        re.I,
                    )
                ):
                    facts["board"].append(Fact((_number(m[1]), _number(m[2])), index, ruling))
                    previous_size = m.end()
            # A confirmed "Red or Blue" still leaves the first move undecided.
            if ruling == "first move" and (
                options := re.fullmatch(
                    rf"(?:either )?({_SIDE})\s+or\s+({_SIDE})[.!?]?", sentence, re.I
                )
            ):
                for name in options.groups():
                    facts["first"].append(Fact(_side(name), index, ruling))
            else:
                starter = "First move: " + sentence if ruling == "first move" else sentence
                for m in _STARTS.finditer(starter):
                    facts["first"].append(Fact(_side(m[1] or m[2]), index, ruling))
            for m in _ALIAS.finditer(sentence):
                left, right = _side(m[1]), _side(m[2])
                if left.startswith("Player ") != right.startswith("Player "):
                    facts["alias"].append({left, right})
            if ruling == "winning line" and (m := _GOAL_RULING.fullmatch(sentence)):
                count = _number(m[2]) * (-1 if m[1] else 1)
                facts["goal"].append(Fact(count, index, ruling))
            for m in _GOAL.finditer(sentence):
                if ruling == "winning line" or re.search(
                    r"\b(?:wins?|winning|winner|goal|first|victory)\b", sentence, re.I
                ):
                    facts["goal"].append(Fact(_number(m[1]), index, ruling))
            for m in _MOVE_COUNT.finditer(sentence):
                if ruling == "turn sequence" or re.search(
                    r"\b(?:per turn|each turn|on (?:a|their|your) turn|take turns|alternat\w*)\b",
                    sentence,
                    re.I,
                ):
                    facts["moves"].append(
                        Fact(1 if m[1].lower() == "a" else _number(m[1]), index, ruling)
                    )
            if (
                (match := _SCOPE.search(sentence))
                and not _NEGATED.search(sentence[: match.start()])
                and not re.match(
                    r"\s+(?:(?:is|are) )?(?:forbidden|disallowed|disabled)\b",
                    sentence[match.end() :],
                    re.I,
                )
            ):
                facts["scope"].append(Fact(True, index, ruling))
    return facts


def review_rules(markdown: str) -> dict:
    """Check English rules conservatively and attach the original lines to each question."""
    lines = markdown.splitlines()
    rows = list(_lines(markdown))
    body = " ".join(line.lower() for _, line, _ in rows)
    decided = {topic for _, _, topic in rows if topic}
    facts = _facts(rows)
    questions = []

    def ask(key, topic, kind, question, evidence=(), choices=()):
        if topic.casefold() in decided and not any(f.ruling == topic.casefold() for f in evidence):
            return
        questions.append(
            dict(
                key=key,
                topic=topic,
                kind=kind,
                question=question,
                evidence=_evidence(lines, [f.line for f in evidence]),
                choices=list(choices)[:4],
            )
        )

    def distinct(key, topic):
        # Keep one citation for each active value, so repeated or superseded
        # statements cannot displace the conflicting line in the evidence.
        label = topic.casefold()
        entries = {}
        for fact in facts[key]:
            if label not in decided or fact.ruling == label:
                entries.setdefault(fact.value, fact)
        return list(entries), list(entries.values())

    # "6x7" alone need not mean six columns. Accept either convention when
    # one description names both axes. Preserve explicitly different axes.
    named = {
        f.value
        for f in facts["board"]
        if f.named_axes and ("board size" not in decided or f.ruling == "board size")
    }
    if named:
        facts["board"] = [f for f in facts["board"] if f.named_axes or f.value[::-1] not in named]
    size, boards = distinct("board", "Board size")
    if len(size) > 1:
        ask(
            "board",
            "Board size",
            "conflict",
            "Which board should the players use?",
            boards,
            [
                f"Use a board with {b} rows and {a} columns."
                if (a, b) in named
                else f"Use a {a} \u00d7 {b} board."
                for a, b in size
                if 1 <= a <= 19 and 1 <= b <= 19
            ],
        )
    elif size and (max(size[0]) > 19 or min(size[0]) < 1):
        ask(
            "board",
            "Board size",
            "scope",
            "Studio supports up to 19 rows and 19 columns. What playable size should it use?",
            boards,
        )
    elif (
        not size
        and re.search(r"\b(?:board|grid|squares?|cells?)\b", body)
        and not re.search(
            rf"\b{_NUMBER}[ -]+(?:rows?|columns?|cells?|squares?|hexes|intersections|"
            r"vertices|nodes|spaces?|spots?|sockets?)\b",
            body,
        )
        and not _SIZE.search(body)
    ):
        ask("board", "Board size", "missing", "What does the board look like, and how large is it?")

    scope, conflicts = distinct("scope", "Game format")
    if conflicts:
        issue = next((key for key in scope if key in _FORMATS), None)
        ask(
            "scope",
            "Game format",
            "scope",
            _FORMATS[issue][1]
            if issue
            else "Use two opponents, public information and no chance. What should change?",
            conflicts,
        )

    starters, first_moves = distinct("first", "First move")
    if len(starters) == 2 and set(starters) in facts["alias"]:
        starters = starters[:1]
    if len(starters) > 1:
        ask(
            "first",
            "First move",
            "conflict",
            "Who makes the first move?",
            first_moves,
            [f"{name} moves first." for name in starters],
        )
    elif not starters and not re.search(
        r"\b(?:starts?|starting|begins?|first turn|first move|"
        r"goes first|moves first|plays first)\b",
        re.sub(
            r"\b(?:starting position|(?:starts?|begins?) "
            r"(?:with|on|at|in|empty|blank|unoccupied))\b",
            "",
            body,
        ),
    ):
        ask(
            "first",
            "First move",
            "missing",
            "Who makes the first move?",
            choices=["Player 1 moves first.", "Player 2 moves first."],
        )

    # A move's destination can be vacant even when the starting layout is unknown.
    layout = re.sub(
        r"\b(?:to|into|onto|on|in|any|an)\s+"
        r"(?:(?:any|an?|the|adjacent|other|nearby|orthogonally|directly)\s+){0,4}"
        r"(?:empty|vacant|unoccupied)\s+(?:cells?|spaces?|squares?|spots?|hexes?)\b",
        "",
        body,
    )
    if not re.search(
        r"\b(?:empt\w+|setup|set up|initial\w*|starts? with|begins? with|placed|blocked|"
        r"unoccupied|vacant|pieces? each)\b",
        layout,
    ):
        ask(
            "setup",
            "Starting position",
            "missing",
            "What is on the board before the first move?",
            choices=["The board starts empty."],
        )

    counts, turns = distinct("moves", "Turn sequence")
    if len(counts) > 1:
        ask(
            "moves",
            "Turn sequence",
            "conflict",
            "How many placements make one ordinary turn?",
            turns,
            [f"Place exactly {n} {'piece' if n == 1 else 'pieces'} per turn." for n in counts],
        )
    elif not re.search(
        r"\b(?:plac(?:e[sd]?|ing)|puts?|drop\w*|mark\w*|mov(?:e[sd]?|ing)|"
        r"tak(?:e|es|ing)(?! turns?\b)|remov\w+|captur\w+|draws? a|choos\w+|select\w+|"
        r"add\w+|slide\w*|play[s]?\s+(?:a|one|on)|pass\w*)\b",
        _NO_MOVES.sub("", _STARTS.sub("", body)),
    ):
        ask(
            "moves",
            "Turn sequence",
            "missing",
            "What can a player do on a turn, and which moves are legal?",
        )

    goals, targets = distinct("goal", "Winning line")
    line_limit = None
    if len(size) == 1 and not re.search(r"\b(?:wrap\w*|torus|toroidal)\b", body):
        line_limit = max(size[0])
    if len(goals) > 1:
        ask(
            "goal",
            "Winning line",
            "conflict",
            "How many in a row are needed to win?",
            targets,
            [
                f"A line of {n} in a row wins."
                for n in goals
                if n >= 1 and (line_limit is None or n <= line_limit)
            ],
        )
    elif goals and goals[0] < 1:
        ask(
            "goal",
            "Winning line",
            "conflict",
            "A winning line needs at least one piece. How many in a row are needed to win?",
            targets,
        )
    elif goals and line_limit is not None and goals[0] > line_limit:
        ask(
            "goal",
            "Winning line",
            "conflict",
            f"A straight line of {goals[0]} does not fit on "
            f"a {size[0][0]} \u00d7 {size[0][1]} board. What should win?",
            boards + targets,
        )
    elif not re.search(
        r"\b(?:wins?|winning|winner|loses?|loser|victory|scores?|most points|"
        r"highest|fewest|last (?:player|move)|defeat\w*)\b",
        re.sub(r"\b(?:if nobody wins|if no one wins|without winning|no winner)\b", "", body),
    ):
        ask("win", "Win condition", "missing", "What ends the game, and how is the winner decided?")

    endings, outcomes = distinct("ending", "No legal moves")
    if len(endings) > 1:
        ask(
            "ending",
            "No legal moves",
            "conflict",
            "What happens when the player to move has no legal action?",
            outcomes,
            endings,
        )
    elif not re.search(
        r"\b(?:draws?|drawn|tie[sd]?|tiebreak\w*|stalemate|cannot move|can.t move|"
        r"no (?:more |legal |valid )*(?:moves?|actions?)|last (?:move|player|piece|stone)|"
        r"pass(?:es)?|repetit\w+|repeated position|board (?:is )?full|full board|"
        r"board fills)\b",
        body,
    ):
        ask(
            "ending",
            "No legal moves",
            "missing",
            "What happens if nobody can make a winning move and play cannot continue?",
            choices=[
                "If no legal moves remain and nobody has won, the game is a draw.",
                "The player who cannot move loses.",
            ],
        )
    report = dict(
        source="local",
        summary="A quick check of the written rules. You decide which rulings to keep.",
        questions=sorted(questions, key=lambda q: q["kind"] not in _BLOCKING),
    )
    # Use the same parsed rows for review links and for rule precedence.
    # Return line numbers only. The draft stays with the editor.
    if hints := _guidance(rows, counts):
        report["guidance"] = hints
    if decided:
        report["ruling_lines"] = [index for index, _, topic in rows if topic]
    return report


def require_consistent(markdown: str):
    """Stop only on concrete contradictions or scope conflicts. Other prompts are advisory."""
    report = review_rules(markdown)
    if any(item["kind"] in _BLOCKING for item in report["questions"]):
        raise NeedsRulingError(report)


def review_document(markdown, design, *, account=None, expected_connection=None):
    """Review new prose only. Passing an account represents explicit consent for one call."""
    if design.method != "chatgpt":
        return dict(
            source="local",
            summary="This design already has executable rules. Studio checks them before training.",
            questions=[],
        )
    if account is not None:
        from selfplay.studio.semantic import review_with_plan

        report = review_with_plan(markdown, account, expected_connection=expected_connection)
        # CLI, HTTP and Studio must all surface the local checks that submission
        # will enforce, even if the optional model review overlooked one.
        local = review_rules(markdown)
        if "guidance" in local:
            report["guidance"] = local["guidance"]
        blockers = {q["topic"].casefold(): q for q in local["questions"] if q["kind"] in _BLOCKING}
        # A partial model citation or an unplayable suggestion should not displace
        # the concrete conflict, its verified evidence or its available rulings.
        if blockers:
            report["summary"] = "The local check found rules to resolve before implementation."
            report["questions"] = list(blockers.values()) + [
                q for q in report["questions"] if q["topic"].casefold() not in blockers
            ]
        return report
    return review_rules(markdown)
