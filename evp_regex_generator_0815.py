#!/usr/bin/env python3
"""
EVP 短语 → 正则表达式生成器。

phrase_to_regex 把标准化短语转成正则，配合预处理器在归一化文本上匹配：
预处理器已完成词形还原、代词/物主归一、缩写展开、小写化，故正则只写词原形
与归一化占位符（sb→_sb_、your、be 等）。

对外接口：generate_regex / phrase_to_regex（短语→正则）；process_file（批量写入正则列）。
短语表仅含多词短语，不含单词条目。
"""

import re
from pathlib import Path
from evp_linguistic_data import (
    VERB_FORMS, INFLECTION_TO_BASE,
    CONTRACTIONS as _PHRASE_CONTRACTIONS,
    IRREG_VERB   as _IRREG_VERB,
    _TIMEUNIT_RE, _NUM_RE, _DET, _SBPOS_RE,
    JJ_ING_ADJECTIVES as _JJ_ING_ADJECTIVES,
    JJ_ED_ADJECTIVES  as _JJ_ED_ADJECTIVES,
    PHRASE_VERB_SKIP  as _PHRASE_VERB_SKIP,
    VERB_NEG_LA       as _VERB_NEG,
    SB_NOT_VERB_LA    as _SB_NOT_VERB,
)
from evp_special_cases import match_special_case, MERGE_PATTERNS

# 动词原形还原：与预处理器 FixedPreprocessor 一致（不规则表 + WordNet 动词还原），
# 使短语侧生成的原形与句子归一化后的形态对齐。
_LEM = None
def _verb_lemma(w):
    global _LEM
    if _LEM is None:
        from nltk.stem import WordNetLemmatizer
        _LEM = WordNetLemmatizer()
    return _IRREG_VERB.get(w) or _LEM.lemmatize(w, 'v')

# ─────────────────────────────────────────────────────────────
# 2. 占位符
# ─────────────────────────────────────────────────────────────
PH_ELLIPSIS  = '\x00ELL\x00'
PH_NUM       = '\x00NUM\x00'
PH_SBPOS     = '\x00SBPOS\x00'
PH_SB        = '\x00SB\x00'
PH_STH       = '\x00STH\x00'
PH_SWH       = '\x00SWH\x00'    # swh (somewhere) 占位符
PH_DO_STH    = '\x00DOSTH\x00'    # do sth 元占位符
PH_DOING_STH = '\x00DOINGSTH\x00' # doing sth 元占位符
# 泛化占位符（来自输入表的 _adj_/_noun_/_adv_/_verb_/_timeunit_ 标记）
PH_ADJ      = '\x00ADJ\x00'      # _adj_：形容词/过去分词位置
PH_NOUN     = '\x00NOUN\x00'     # _noun_：普通名词位置
PH_ADV      = '\x00ADV\x00'      # _adv_：副词位置
PH_VERB     = '\x00VERB\x00'     # _verb_：动词位置
PH_TIMEUNIT = '\x00TIMEUNIT\x00' # _timeunit_：时间单位位置
PH_NUMUNIT = '\x00NUMUNIT\x00'   # number + time/distance unit
PH_NUMUNIT_ADJ = '\x00NUMUNITADJ\x00'  # number-timeunit adjective

_DISTUNIT_RE = r'(?:miles?|metres?|meters?|kilometres?|kilometers?|kms?|feet|foot|yards?|inches?)'
# 补充少量预处理会还原、但现有词形表里缺失的过去分词/形容词化形式。
_EXTRA_LEMMA_ALTS = {
    'torn': 'tear',
    'borne': 'bear',
    'worn': 'wear',
    'sworn': 'swear',
    'shaken': 'shake',
    'sunken': 'sink',
    'misunderstood': 'misunderstand',
}
# 两词短语默认不自动放宽；这些固定表达经 bad case 确认可安全补原形分支。
_INFLECTION_ALT_WHITELIST = {
    'spare a thought for sb',
    'with flying colours',
    'nothing ventured, nothing gained',
}
# ── 参考 patterns.py 的槽位基础表达式 ─────────────────────────────
# 输入句子已由 FixedPreprocessor 归一化：小写、动词还原、he/she/they → _sb_，
# 物主代词 → your。因此这里的槽位表达式按“归一化文本”设计，而不是原文。
WS = r'\s+'
WORD_CORE = r'\w+'
WORD = WORD_CORE
_FUNC_STOP = r'(?:and|or|to|of|for|with|from|in|on|at|by|as|into|over|under|within|without|about|between)'
_DET_SLOT = r'(?:a|an|the|this|that|these|those|your|its|some|any|no)'
_PRON_THING = r'(?:it|this|that|these|those|something|anything|everything|nothing)'
_HUMAN_NOUN = r'(?:person|people|man|woman|boy|girl|guy|kid|child|children|mother|father|mom|dad|friend|teacher|student|customer|client|patient|officers?|addicts?|classmates?|colleagues?|residents?|fans?|players?|audiences?|workers?|staff|teenagers?|adults?|artists?|journalists?|politicians?|writers?|actors?|doctors?|nurses?|parents?|employees?|employers?|members?|neighbou?rs?|visitors?|guests?|leaders?|managers?|boss(?:es)?|partners?|couples?|famil(?:y|ies)|relatives?|wives|wife|daughters?|sons?|sisters?|brothers?|rebels?|winners?|waitresses?|solicitors?|police)'

def _load_wordlist(path: str) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    words = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip().lower()
        if line and not line.startswith('#'):
            words.append(line)
    return sorted(set(words))

def _make_alt(words: list[str]) -> str:
    return r'(?:%s)' % '|'.join(re.escape(w) for w in words) if words else r'(?:$^)'

_VERB_STOPWORDS = _load_wordlist(str(Path(__file__).with_name('verb_stoplist.txt')))
_VERB_STOP = _make_alt(_VERB_STOPWORDS)
_MOD_WORD = rf'(?!\b{_FUNC_STOP}\b){WORD}'
_NOUNISH = rf'(?!\b{_VERB_STOP}\b)(?!\b{_FUNC_STOP}\b)(?:{WORD})(?<!ing)(?<!ed)'
# sb：归一化人称代词 _sb_，保留 you/i；名词短语必须以人类名词收尾，前面可容忍1-2个普通修饰词。
_SB_MOD = rf'(?!\b{_FUNC_STOP}\b){WORD}'
_SB_NP = rf'(?:{_DET_SLOT}{WS})?(?:{_SB_MOD}{WS}){{0,2}}{_HUMAN_NOUN}'
_SB_GROUP_ADJ = r'(?:the\s+(?:young|old|elderly|rich|poor|unemployed|disabled))'
_SB_SLOT_RE = rf'(?:_sb_|you|i\b|{_SB_GROUP_ADJ}|{_SB_NP})'
# sth：事物代词、限定词短名词组、动名词、或 1-3 个 noun-ish 词；排除功能词/常见动词头词。
_STH_GERUND = rf'(?!\b{_FUNC_STOP}\b){WORD}ing(?:{WS}{_NOUNISH}){{0,2}}'
_STH_SLOT_RE = rf'(?!(?:place|part)\b)(?:{_PRON_THING}|{_DET_SLOT}(?:{WS}{_MOD_WORD}){{0,2}}{WS}{_NOUNISH}|{_STH_GERUND}|{_NOUNISH}(?:{WS}{_NOUNISH}){{0,2}})'
_SWH_SLOT_RE = rf'(?!\b{_FUNC_STOP}\b){WORD}(?:{WS}(?!\b{_FUNC_STOP}\b){WORD})?'
_ACTION_VERB_ALLOW = r'(?:have|get|do|make|take|tell|bring|ask|help|be|let)'
_ACTION_VERB_RE = rf'(?:(?!\b{_FUNC_STOP}\b){_ACTION_VERB_ALLOW}|(?!\b{_VERB_STOP}\b)(?!\b{_FUNC_STOP}\b){WORD}(?<!ing)(?<!ed))'

# ── do/doing sth 占位符展开式 ─────────────────────────────────
# do sth：动作动词 + 可选宾语槽，避免把功能词/常见轻动词误当动作核心。
_PH_DO_STH_RE    = _ACTION_VERB_RE + rf'(?:{WS}{_STH_SLOT_RE})?'
# doing sth：归一化后 gerund 已还原为原形，沿用同一动作动词槽。
_PH_DOING_STH_RE = _ACTION_VERB_RE + rf'(?:{WS}{_STH_SLOT_RE})?'

def _expand_contractions(phrase: str) -> str:
    """展开短语中的缩写，使生成的正则与预处理后的文本一致。"""
    def replace(m):
        token = m.group(0).lower().replace('\u2019', "'")
        return _PHRASE_CONTRACTIONS.get(token, m.group(0))
    return re.sub(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)+", replace, phrase, flags=re.I)


def _unit_regex(unit: str) -> str:
    u = unit.lower()
    if u in {'foot', 'feet'}:
        return r'(?:foot|feet)'
    if u in {'meter', 'meters', 'metre', 'metres'}:
        return r'(?:meters?|metres?)'
    if u in {'kilometer', 'kilometers', 'kilometre', 'kilometres', 'km', 'kms'}:
        return r'(?:kilometers?|kilometres?|kms?)'
    if u.endswith('ies'):
        base = u[:-3] + 'y'
        return re.escape(base) + r'(?:y|ies)'
    if u.endswith('s') and not u.endswith('ss'):
        return re.escape(u[:-1]) + r's?'
    return re.escape(u) + r's?'


def _generalize_num_unit_patterns(p: str, notes: list):
    """对数字/时间/距离单位做可选扩展：NUM+UNIT 与 NUM-UNIT 结构泛化。"""
    unit_pat = rf'(?:{_TIMEUNIT_RE}|{_DISTUNIT_RE})'
    num_pat = _NUM_RE

    def repl_adj(m):
        unit = m.group('unit')
        return f'\x00NUMUNITADJ<{_unit_regex(unit)}>\x00'

    def repl_pair(m):
        unit = m.group('unit')
        return f'\x00NUMUNIT<{_unit_regex(unit)}>\x00'

    p2 = re.sub(rf'(?i)\b(?:{num_pat})\s*-\s*(?P<unit>{unit_pat})\b', repl_adj, p)
    p2 = re.sub(rf'(?i)\b(?:{num_pat})\s+(?P<unit>{unit_pat})\b', repl_pair, p2)
    if p2 != p:
        notes.append('数字/时间距离单位泛化')
        p = p2
    return p, notes


def escape_for_regex(s):
    result = []
    for ch in s:
        if ch in r'\^$*+?{}()|[]':
            result.append('\\' + ch)
        else:
            result.append(ch)
    return ''.join(result)

# ─────────────────────────────────────────────────────────────
# 6. 核心正则生成
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# 6. 核心正则生成流水线
# ─────────────────────────────────────────────────────────────

def _unique_notes(notes):
    seen, unique = set(), []
    for n in notes:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    return unique


def _normalize_phrase_side(phrase: str):
    """短语标准化：缩写、残留括号、固定前缀保护、动词还原、代词归一。"""
    p = str(phrase).strip()
    notes = []

    p_expanded = _expand_contractions(p)
    if p_expanded != p:
        notes.append('缩写展开')
        p = p_expanded

    if '(' in p or ')' in p:
        p = p.replace('(', '').replace(')', '')
        notes.append('残留括号清理')

    if re.search(r'\bused\s+to\b', p, re.IGNORECASE):
        p = re.sub(r'\bused\s+to\b', '\x00USEDTO\x00', p, flags=re.IGNORECASE)
    if re.match(r'^be\s+going\s+to\b', p, re.IGNORECASE):
        p = re.sub(r'^be\s+going\s+to\b', '\x00BEGOINGTO\x00', p, flags=re.IGNORECASE)
        notes.append('be going to→固定前缀')

    p = re.sub(r'\bcannot\b', 'can not', p, flags=re.IGNORECASE)

    raw_tokens = p.split()
    allow_inflection_alt = len(raw_tokens) >= 3 or str(phrase).strip().lower() in _INFLECTION_ALT_WHITELIST
    new_toks = []
    for tok in raw_tokens:
        tl = tok.lower()
        if '\x00' in tok or tl in _PHRASE_VERB_SKIP:
            new_toks.append(tok)
        elif tl in _JJ_ING_ADJECTIVES:
            new_toks.append(tok)
        elif tl.endswith('ed') or tl in _JJ_ED_ADJECTIVES or tl in INFLECTION_TO_BASE or tl in _IRREG_VERB or tl in _EXTRA_LEMMA_ALTS:
            lemma = _EXTRA_LEMMA_ALTS.get(tl) or INFLECTION_TO_BASE.get(tl) or _IRREG_VERB.get(tl) or _verb_lemma(tl)
            if lemma and lemma != tl:
                if allow_inflection_alt:
                    new_toks.append(f'\x00EDALTS\x00{tl}|{lemma}\x00ENDALT\x00')
                else:
                    # 两词短语不额外放宽为 original|lemma，但仍需与句子归一化保持一致：使用 lemma。
                    new_toks.append(lemma)
            else:
                new_toks.append(tok)
        elif tl.endswith('ing') and tl[:-3] in VERB_FORMS:
            lemma = tl[:-3]
            new_toks.append(f'\x00EDALTS\x00{tl}|{lemma}\x00ENDALT\x00' if allow_inflection_alt else lemma)
        elif tl.endswith('ing') and tl[:-4] in VERB_FORMS:
            lemma = tl[:-4]
            new_toks.append(f'\x00EDALTS\x00{tl}|{lemma}\x00ENDALT\x00' if allow_inflection_alt else lemma)
        elif tl.endswith('s') and not tl.endswith('ss') and tl[:-1] in VERB_FORMS:
            new_toks.append(tl[:-1])
        elif tl in ('can', 'may'):
            alt = 'can|could' if tl == 'can' else 'may|might'
            new_toks.append(f'\x00EDALTS\x00{alt}\x00ENDALT\x00')
        else:
            new_toks.append(tok)
    p_lemmed = ' '.join(new_toks)
    if p_lemmed != p:
        notes.append('动词还原')
        p = p_lemmed

    p = re.sub(r'\b(himself|herself|themselves|myself|ourselves|oneself)\b', 'yourself', p, flags=re.IGNORECASE)
    p = re.sub(r"\bone's\b", 'your', p, flags=re.IGNORECASE)
    p = re.sub(r'\b(their|my|his|our)\b', 'your', p, flags=re.IGNORECASE)
    p = re.sub(r'\b(me|him|her|them|us)\b', 'sb', p, flags=re.IGNORECASE)
    p = re.sub(r'\bsomewhere\b', 'swh', p, flags=re.IGNORECASE)
    if re.search(r'\bsomething\b', p, re.IGNORECASE):
        is_literal = bool(re.match(r'^something\b', p, re.IGNORECASE) or re.search(r'(?:\bor\b|\bof\b|\bbe\b)\s+something\b', p, re.IGNORECASE))
        if not is_literal:
            p = re.sub(r'\bsomething\b', 'sth', p, flags=re.IGNORECASE)

    p = re.sub(r"(?<!\bsb)'s\b", r" 's", p)
    if re.search(r'\b(?:had|have)\s+better\b', p, re.IGNORECASE):
        p = re.sub(r'\b(?:had|have)\s+better\b', '\x00HADBETTER\x00', p, flags=re.IGNORECASE)
        notes.append('had better→(?:have|would)')
    return p, notes


def _apply_merge_and_leading_be(p: str, notes: list):
    """词形/枚举泛化前置：decade 合并、开头 be 近邻约束。"""
    for pattern, merged_regex, merge_note in MERGE_PATTERNS:
        if pattern.match(p):
            return p, notes, True, merged_regex, merge_note, False
    leading_be = None
    if re.match(r'^be\s+', p, re.IGNORECASE):
        p = re.sub(r'^be\s+', '', p, flags=re.IGNORECASE)
        # be 开头短语通常允许省略 be，以减少带 gap 的 be 近邻匹配成本；
        # 但 be + 单词 的两词短语若省略 be 只剩一个 token，容易造成大量误匹配，仍保留 be 必需。
        token_count = len([t for t in p.split() if t])
        if token_count <= 1:
            leading_be = 'required'
            notes.append('开头be→短短语保留be必需')
        else:
            leading_be = 'optional'
            notes.append('开头be→可省略')
    return p, notes, False, None, None, leading_be


def _protect_placeholders_and_literals(p: str, notes: list):
    """占位符保护：meta placeholders、sb/sth/swh、泛化槽、标点、数字、被动信息。"""
    if re.search(r'\bdoing\s+sth\b', p, re.IGNORECASE):
        p = re.sub(r'\bdoing\s+sth\b', PH_DOING_STH, p, flags=re.IGNORECASE)
        notes.append('doing sth→元占位符')
    if re.search(r'\bdo\s+sth\b', p, re.IGNORECASE):
        p = re.sub(r'\bdo\s+sth\b', PH_DO_STH, p, flags=re.IGNORECASE)
        notes.append('do sth→元占位符')

    p = re.sub(r"\bsb's\b", PH_SBPOS, p, flags=re.IGNORECASE)
    p = re.sub(r'\bsb\b', PH_SB, p, flags=re.IGNORECASE)
    p = re.sub(r'\bsth\b', PH_STH, p, flags=re.IGNORECASE)
    p = re.sub(r'\bswh\b', PH_SWH, p, flags=re.IGNORECASE)
    p = re.sub(r'\b_adj_\b', PH_ADJ, p, flags=re.IGNORECASE)
    p = re.sub(r'\b_noun_\b', PH_NOUN, p, flags=re.IGNORECASE)
    p = re.sub(r'\b_adv_\b', PH_ADV, p, flags=re.IGNORECASE)
    p = re.sub(r'\b_verb_\b', PH_VERB, p, flags=re.IGNORECASE)
    p = re.sub(r'\b_timeunit_\b', PH_TIMEUNIT, p, flags=re.IGNORECASE)
    p, notes = _generalize_num_unit_patterns(p, notes)

    if '...' in p:
        p = re.sub(r'([A-Za-z0-9])(\.\.\.)', r'\1 \2', p)
        p = re.sub(r'(\.\.\.)([A-Za-z0-9])', r'\1 \2', p)
        p = p.replace('...', PH_ELLIPSIS)
        notes.append('省略号')

    end_punct = ''
    p_stripped = p.rstrip()
    if p_stripped.endswith('?'):
        p, end_punct = p_stripped[:-1].rstrip(), r'\s*\?'
    elif p_stripped.endswith('!'):
        p, end_punct = p_stripped[:-1].rstrip(), r'\s*!'
    elif p_stripped.endswith('.'):
        p, end_punct = p_stripped[:-1].rstrip(), r'\s*\.'
        notes.append('句末点号')
    elif p_stripped.endswith(','):
        p, end_punct = p_stripped[:-1].rstrip(), r'\s*,'
        notes.append('句末逗号')

    if re.search(r'\d', p):
        p = re.sub(r'\d+(?:[.,]\d+)*[a-z%]*', '\x00NUM\x00', p)
        notes.append('数字')
    if p.count('\x00NUM\x00') >= 2:
        p = re.sub(r'\x00NUM\x00(?:\s*,\s*|\s+)\x00NUM\x00(?:(?:\s*,\s*|\s+)\x00NUM\x00)*', lambda _: '\x00NUM\x00', p)

    passive_verb = passive_sb_pos = None
    pt = [t for t in p.split(' ') if t]
    if len(pt) >= 2 and pt[0] and pt[0].isalpha() and '\x00' not in pt[0]:
        if pt[1] == PH_SB:
            passive_verb, passive_sb_pos = pt[0].lower(), 'second'
            notes.append('含被动备选')
        elif pt[-1] == PH_SB and len(pt) >= 3:
            passive_verb, passive_sb_pos = pt[0].lower(), 'last'
            notes.append('含被动备选')
    return p, notes, end_punct, passive_verb, passive_sb_pos


def _escape_tokens(p: str):
    """token 转义：保护内部占位符，普通 token 转为 regex 字面量。"""
    result_tokens = []
    for token in p.split(' '):
        if not token:
            continue
        if '\x00' in token:
            alt_m = re.match(r'\x00EDALTS\x00(.+?)\x00ENDALT\x00', token)
            if alt_m:
                parts = alt_m.group(1).split('|')
                result_tokens.append('(?:' + '|'.join(escape_for_regex(pt) for pt in parts) + ')')
            else:
                result_tokens.append(token)
            continue
        if '-' in token and not token.startswith('-') and not token.endswith('-'):
            result_tokens.append(r'\s*-\s*'.join(escape_for_regex(pt) for pt in token.split('-')))
        else:
            result_tokens.append(escape_for_regex(token))
    return ' '.join(result_tokens)


def _restore_placeholders(p: str):
    """占位符恢复：把保护符替换为最终 regex 片段。"""
    p = p.replace(PH_ELLIPSIS, r'(?:\S+(?:\s+\S+){0,5})?')
    p = p.replace(PH_SBPOS, _SBPOS_RE)
    p = p.replace(PH_SB, _SB_SLOT_RE)
    p = p.replace(PH_STH, _STH_SLOT_RE)
    p = p.replace(PH_SWH, _SWH_SLOT_RE)
    p = p.replace(PH_DO_STH, _PH_DO_STH_RE)
    p = p.replace(PH_DOING_STH, _PH_DOING_STH_RE)
    p = p.replace('\x00HADBETTER\x00', r'(?:have|would)\s+better')
    p = p.replace('\x00NUM\x00', _NUM_RE)
    p = p.replace('\x00USEDTO\x00', r'used?\s+to')
    p = p.replace('\x00BEGOINGTO\x00', r'(?:be|is|are|was|were|am|been)\s+(?:going|go)\s+to')
    p = p.replace(PH_ADJ, _MOD_WORD)
    p = p.replace(PH_NOUN, _NOUNISH)
    p = p.replace(PH_ADV, _MOD_WORD)
    p = p.replace(PH_VERB, _ACTION_VERB_RE)
    p = p.replace(PH_TIMEUNIT, _TIMEUNIT_RE)
    p = re.sub(r'\x00NUMUNITADJ<([^>]+)>\x00', lambda m: _NUM_RE + r'\s*-\s*' + m.group(1), p)
    p = re.sub(r'\x00NUMUNIT<([^>]+)>\x00', lambda m: _NUM_RE + r'\s+' + m.group(1), p)
    p = re.sub(r' +', r'\\s+', p)
    p = re.sub(r'\\s\+([.,;:])', r'\\s*\1', p)
    return p


def _assemble_regex(p: str, leading_be, end_punct: str):
    """最终组装：边界、开头 be 处理、句末标点。"""
    end_suffix = (r'(?:' + end_punct + r')?' if end_punct else '')
    be_gap = 2
    be_copula = r'(?:be|is|are|was|were|am|been|being)'
    be_required = r'%s(?:\s+\w+){0,%d}\s+' % (be_copula, be_gap)
    if leading_be == 'required':
        be_prefix = be_required
    elif leading_be == 'optional':
        be_prefix = r'(?:' + be_required + r')?'
    else:
        be_prefix = ''
    return r'(?i)\b' + be_prefix + p + (r'\b' if not end_punct else '') + end_suffix


def _postprocess_regex(regex: str, phrase: str, end_punct: str, passive_verb, passive_sb_pos):
    """后处理：冠词泛化/可选化、末尾名词单复数、被动态备选。"""
    fixed_a_phrases = {'a few', 'a bit', 'a lot', 'a while', 'a minute', 'a moment', 'a second', 'a little', 'a great deal'}
    orig_lower = phrase.strip().lower()
    skip_det = any(orig_lower == fp or orig_lower.startswith(fp + ' ') for fp in fixed_a_phrases)
    if not skip_det:
        regex = re.sub(r'(?<=\\b)an?(?=\\s\+|\\b)', _DET, regex)
        regex = re.sub(r'(?<=\\s\+)an?(?=\\s\+|\\b)', _DET, regex)
        det_space = _DET + r'\s+'
        det_opt = r'(?:' + det_space + r')?'
        regex = regex.replace(r'\b' + det_space, r'\b' + det_opt)
        regex = regex.replace(r'\s+' + det_space, r'\s+' + det_opt)

    if not end_punct:
        def _plural(m):
            w = m.group(1)
            if re.search(r'[bcdfghjklmnpqrstvwxz]y$', w):
                return w[:-1] + r'(?:y|ies)' + m.group(2)
            suf = r'(?:es)?' if re.search(r'(?:ss|sh|ch|s|x|z)$', w) else r's?'
            return w + suf + m.group(2)
        regex = re.sub(r'([a-z]{3,})(\\b)$', _plural, regex)

    if passive_verb:
        sb_re = _SB_SLOT_RE
        if passive_sb_pos == 'second':
            act_start = r'(?i)\b' + passive_verb + r'\s+' + sb_re + r'\s+'
            if regex.startswith(act_start):
                rest = regex[len(act_start):]
                act_inner = r'\b' + passive_verb + r'\s+' + sb_re + r'\s+' + rest
                pass_inner = r'\b' + sb_re + r'\s+be\s+' + passive_verb + r'\s+' + rest
                regex = r'(?i)(?:' + act_inner + r'|' + pass_inner + r')'
        elif passive_sb_pos == 'last':
            sb_tail = r'\s+' + sb_re + r'\b'
            if regex.endswith(sb_tail):
                act_core = regex[len(r'(?i)\b'):-len(sb_tail)]
                act_inner = r'\b' + act_core + sb_tail
                pass_inner = r'\b' + sb_re + r'\s+be\s+' + act_core + r'\b'
                regex = r'(?i)(?:' + act_inner + r'|' + pass_inner + r')'
    return regex


def phrase_to_regex(phrase):
    """
    将已拆分、标准化的 EVP 短语转换为正则表达式。

    流水线：短语标准化 → 合并/开头 be 处理 → 占位符保护
    → token 转义 → 占位符恢复 → 最终组装 → 后处理。
    返回 (regex_str, notes_str)。
    """
    special = match_special_case(phrase)
    if special is not None:
        return special
    if not phrase or not str(phrase).strip():
        return '', ''

    p, notes = _normalize_phrase_side(phrase)
    p, notes, merged, merged_regex, merge_note, leading_be = _apply_merge_and_leading_be(p, notes)
    if merged:
        return merged_regex, merge_note
    p, notes, end_punct, passive_verb, passive_sb_pos = _protect_placeholders_and_literals(p, notes)
    p = _escape_tokens(p)
    p = _restore_placeholders(p)
    regex = _assemble_regex(p, leading_be=leading_be, end_punct=end_punct)
    regex = _postprocess_regex(regex, phrase=phrase, end_punct=end_punct,
                               passive_verb=passive_verb, passive_sb_pos=passive_sb_pos)
    return regex, '|'.join(_unique_notes(notes))


def generate_regex(phrase_str):
    """短语 → 正则的对外入口，返回 (regex_str, note)。短语表仅含多词短语。"""
    return phrase_to_regex(phrase_str)


# ─────────────────────────────────────────────────────────────
# 6. 表格批处理入口
# ─────────────────────────────────────────────────────────────
# 词表已经在上游完成拆分，本模块只保留“拆分后短语 → regex”的生成能力；
# Excel 读写、重复正则标注和去重输出迁到 evp_regex_workbook，避免生成器继续承担
# “拆分/表格后处理/正则编译”混杂职责。
try:
    from evp_regex_workbook import process_file
except ImportError:
    process_file = None


if __name__ == '__main__':
    import argparse
    if process_file is None:
        raise SystemExit('无法导入 evp_regex_workbook.process_file')

    ap = argparse.ArgumentParser(
        description='为已拆分短语表批量生成正则表达式列，并输出去重正则文件。')
    ap.add_argument('--input', required=True,
                    help='输入短语表 xlsx（已含“拆分后”短语列）')
    ap.add_argument('--output', required=True,
                    help='输出 xlsx（在输入基础上写入“正则表达式”列 + 重复标注）')
    ap.add_argument('--dedup-output', default=None,
                    help='可选：去重正则文件 xlsx（每条唯一正则一行，标注单义/多义）')
    args = ap.parse_args()

    process_file(args.input, args.output, dedup_output_path=args.dedup_output)
