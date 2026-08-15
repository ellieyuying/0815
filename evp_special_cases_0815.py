"""
EVP 短语正则的特例规则表（精简版）。

设计目标：
- 只有在通用生成逻辑会明显过匹配/漏匹配时，才在这里加“触发式”特例；
- 规则按列表顺序匹配，命中即返回；未命中则回到通用生成。

规则两种形态：
1) 声明式  (kind, 触发正则, 输出正则, 备注)
   kind ∈ full / prefix / search
   - full  : 对 phrase.strip() 做 fullmatch
   - prefix: 对 phrase.strip() 做 match（从开头匹配）
   - search: 对 phrase.strip() 做 search（任意位置命中）
2) 函数式  callable(phrase) -> (正则, 备注) | None

注意：
- 本文件是基于“已正确拆分”的 0809 输入表做过一次精简：
  删除了依赖斜杠未拆分格式（含 / 的词条）、_adj_/_adv_ 标记等历史规则。
- decade 合并逻辑仍保留（由 phrase_to_regex 的 Step 0 调用）。
"""

import re
from evp_linguistic_data import DECADE_RE

_I = re.IGNORECASE

def _C(p: str):
    return re.compile(p, _I)


# ── 相似结构合并规则（decade phrases）────────────────────────
# 触发式匹配【短语侧预处理后】的短语（物主代词已归一为 your），命中即把
# teens…nineties 折为一条枚举正则。由 phrase_to_regex 的 Step 0 调用。
MERGE_PATTERNS = [
    (_C(r'^be in your ' + DECADE_RE + r'$'),
     r'(?i)\bbe\s+in\s+your\s+' + DECADE_RE + r'\b', 'decade合并'),
    (_C(r'^in your ' + DECADE_RE + r'$'),
     r'(?i)\bin\s+your\s+' + DECADE_RE + r'\b', 'decade合并'),
    (_C(r'^the ' + DECADE_RE + r'$'),
     r'(?i)\bthe\s+' + DECADE_RE + r'\b', 'decade合并'),
]


# ── 函数式特例：需动态构造正则 ────────────────────────────────

def _everything(phrase: str):
    # be/mean everything：everything 字面匹配，前面接 be 或 mean
    if re.search(r'\beverything\b', phrase, _I):
        core = re.sub(r'^be\s*/', '', phrase, flags=_I).strip()
        if re.match(r'^(\w+)', core):
            return (
                r'(?i)\b(?:be|is|are|was|were|am|mean|means|meant)\s+everything\b',
                '特例-everything字面'
            )
    return None


# ── 特例表（顺序即匹配优先级）────────────────────────────────
SPECIAL_CASES = [
    # be something：保留字面，不走通配逻辑
    ('full',   _C(r'be\s+something'),          r'\bbe\s+something\b', '特例-字面匹配'),

    # used to：词形还原会把 used→use，学习者写的是 used to
    ('prefix', _C(r'used\s+to\b'),            r'(?i)\bused?\s+to\b', '特例-used to'),

    # everything 普通特例之前，先处理完整固定结构，避免被 everything 过早截断。
    ('full',   _C(r'do\s+everything\s+in\s+your\s+power\s+to\s+do\s+sth'),
     r'(?i)\bdo\s+everything\s+in\s+your\s+power\s+to\s+\w+(?:\s+\w+){0,3}\b', '特例-do everything in your power'),

    _everything,

    # be used to sb/sth/doing sth：used 保持字面，要求前面有 be 动词
    ('prefix', _C(r'be\s+used\s+to\b'),
     r'(?i)\b(?:be|is|are|was|were|am|been)\s+(?:used?|use)\s+to\b', '特例-be used to字面/原形'),

    ('full',   _C(r'be\s+coming\s+up'),
     r'(?i)\b(?:be|is|are|was|were|am|been)\s+(?:coming|come)\s+up\b', '特例-be coming up字面/原形'),

    ('full',   _C(r'be\s+a\s+first'),
     r'(?i)\b(?:be|is|are|was|were|am)\s+a\s+first\b', '特例-be a first'),

    ('full',   _C(r'be\s+up\s+to\s+sb'),
     r'(?i)\b(?:be|is|are|was|were|am)\s+up\s+to\b', '特例-be up to字面'),

    # 常见结构性 bad case：用小特例覆盖归一化后的固定搭配。
    ('full',   _C(r'accept\s+responsibility'),
     r'(?i)\baccept\s+(?:\w+\s+){0,2}responsibilit(?:y|ies)\b', '特例-accept responsibility可带修饰'),
    ('full',   _C(r'accept\s+blame'),
     r'(?i)\baccept\s+(?:\w+\s+){0,2}blames?\b', '特例-accept blame可带修饰'),
    ('full',   _C(r'an\s+invasion\s+of\s+privacy'),
     r'(?i)\b(?:a|an|the|this|that|your|my)?\s*invasion\s+of\s+(?:(?:your|my|his|her|their|our|its)\s+)?privac(?:y|ies)\b', '特例-invasion of privacy物主'),
    ('full',   _C(r'base\s+sth\s+on\s+sth'),
     r'(?i)\b(?:base\s+\w+(?:\s+\w+){0,3}\s+on|(?:be\s+)?base\s+on)\s+\w+(?:\s+\w+){0,4}\b', '特例-base sth on sth含被动'),
    ('full',   _C(r'be\s+getting\s+at\s+sth'),
     r'(?i)\b(?:what\s+(?:be|is|are|was|were|am)\s+\w+\s+)?(?:be\s+)?(?:getting|get)\s+at\b', '特例-get at wh位移'),
    ('full',   _C(r'be\s+in\s+(?:bad|poor)\s+taste'),
     r'(?i)\b(?:be\s+)?in\s+(?:\w+\s+){0,2}(?:bad|poor)\s+tastes?\b', '特例-in bad/poor taste带程度词'),
    ('full',   _C(r'be\s+in\s+sb\'s\s+hands'),
     r'(?i)\b(?:be\s+)?in\s+(?:your|the)\s+hands(?:\s+of\s+\w+(?:\s+\w+){0,2})?\b', '特例-in sb hands/of'),
    ('full',   _C(r'carry\s+weight'),
     r'(?i)\bcarry\s+(?:\w+\s+){0,3}weights?\b', '特例-carry weight带修饰'),
    ('full',   _C(r'draw\s+a\s+conclusion'),
     r'(?i)\bdraw\s+(?:a|an|the|this|that|your)?\s*(?:\w+\s+){0,2}conclusions?\b', '特例-draw conclusion带修饰'),
    ('search', _C(r'capture\s+sb\'s\s+(?:attention|imagination|interest)'),
     r'(?i)\bcapture\s+(?:your|the)\s+(?:attention|imagination|interest)\s+of\b', '特例-capture attention of'),
    ('full',   _C(r'be\s+running\s+at\s+sth'),
     r'(?i)\b(?:be\s+)?run\s+at\s+(?:\d+(?:\.\d+)?\s*%?|(?:so\s+)?\w+(?:\s+\w+){0,3})\b', '特例-run at数值/水平'),
    ('full',   _C(r'be\s+the\s+envy\s+of\s+sb'),
     r'(?i)\b(?:be\s+)?the\s+envy\s+of\s+(?:your\s+)?\w+(?:\s+\w+){0,2}\b', '特例-envy of群体'),
    ('full',   _C(r'begin\s+with\s+sth'),
     r'(?i)\bbegins?\s+with\s+(?:the\s+)?\w+(?:\s+[\w\']+){0,3}\b', '特例-begin with字母/对象'),
    ('full',   _C(r'bring\s+sth\s+to\s+an\s+end'),
     r'(?i)\b(?:bring\s+\w+(?:\s+\w+){0,3}\s+to|(?:be\s+)?bring\s+to)\s+(?:a|an|the)?\s*(?:\w+\s+){0,2}end\b', '特例-bring sth to an end'),
    ('prefix', _C(r'class\s+'),
     r'(?i)\b(?:class\s+\w+(?:\s+\w+){0,3}\s+as|(?:be|could\s+be)\s+class\s+as)\b', '特例-class...as/被动'),
    ('full',   _C(r'date\s+from\s+sth'),
     r'(?i)\bdates?\s+from\s+(?:the\s+)?\w+(?:\s+\w+){0,3}\b', '特例-date from'),
    ('full',   _C(r'dedicate\s+sth\s+to\s+sb'),
     r'(?i)\b(?:dedicate\s+\w+(?:\s+\w+){0,3}\s+to|(?:be\s+)?dedicate\s+to)\s+(?:your\s+)?\w+(?:\s+\w+){0,2}\b', '特例-dedicate被动'),
    ('search', _C(r'direct\s+sth\s+(?:against|at|towards)'),
     r'(?i)\b(?:direct\s+\w+(?:\s+\w+){0,3}\s+(?:against|at|towards)|(?:be\s+)?direct\s+(?:against|at|towards))\s+\w+(?:\s+\w+){0,4}\b', '特例-direct被动'),
    ('full',   _C(r'frown\s+(?:on|upon)\s+sth'),
     r'(?i)\b(?:\w+ing\s+)?(?:be\s+)?frown\s+(?:on|upon)\b', '特例-frown on/upon被动'),
    ('search', _C(r'fulfil\s+a\s+(?:function|need|role)'),
     r'(?i)\bfulfil\s+(?:a|an|the)?\s*(?:\w+\s+){0,2}(?:function|need|role)s?\b', '特例-fulfil function/role'),
    ('full',   _C(r'go\s+shopping'),
     r'(?i)\bgo\s+(?:shopping|shop)\b', '特例-go shopping归一化'),
    ('search', _C(r'have\s+a\s+weakness\s+for'),
     r'(?i)\bhave\s+(?:a|an|the)?\s*(?:\w+\s+){0,2}weakness\s+for\s+\w+(?:\s+\w+){0,3}\b', '特例-have weakness for'),

    # 新增结构化/固定表达特例
    ('full',   _C(r'from\s+.*\s+onwards'),
     r'(?i)\bfrom\s+(?:the\s+)?(?:\d+(?:s)?|january|february|march|april|may|june|july|august|september|october|november|december|monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:\s+\d+(?::\d+)?\s*(?:am|pm)?)?\s+onwards\b', '特例-from onwards时间泛化'),
    ('search', _C(r'here\s+.*(?:are|is)'),
     r'(?i)\bhere\s+(?:_sb_|you|it|they|we|i)\s+(?:be|is|are|was|were|am)\b', '特例-here you be位移'),
    ('search', _C(r'it\s+(?:rains|is\s+raining)'),
     r'(?i)\bit\s+(?:rains?|rained|is\s+raining|be\s+rain|(?:be\s+start\s+to\s+rain))\b', '特例-it rains时态'),
    ('full',   _C(r'be\s+misunderstood'),
     r'(?i)\b(?:be\s+)?misunderstand(?:s|ed|ing)?\b', '特例-misunderstood还原'),
    ('full',   _C(r'find\s+common\s+ground'),
     r'(?i)\bfind\s+(?:\w+\s+){0,2}common\s+grounds?\b', '特例-find common ground修饰'),
    ('full',   _C(r'finish\s+with\s+sb'),
     r'(?i)\bfinish\s+with\s+(?:your\s+)?\w+(?:\s+\w+){0,2}\b', '特例-finish with sb'),
    ('full',   _C(r'have\s+an\s+eye\s+for\s+sth'),
     r'(?i)\b(?:have|has|had|got|be\s+get)\s+(?:an?\s+)?(?:\w+\s+){0,2}eye\s+for\b', '特例-have an eye for'),
    ('full',   _C(r'have\s+heard\s+of\s+sb/sth'),
     r'(?i)\b(?:have|has|had|got|would)(?:\s+\w+){0,2}\s+hear\s+of\b', '特例-have heard of'),
    ('search', _C(r'have\s+sth\s+against'),
     r'(?i)\b(?:have|has|had|got|have\s+get)\s+(?:nothing|anything|something|\w+(?:\s+\w+){0,2})\s+against\b', '特例-have sth against'),
    ('full',   _C(r'hold\s+out\s+hope'),
     r'(?i)\bhold\s+(?:\w+\s+)?out\s+(?:any\s+)?hopes?\b', '特例-hold out hope'),
    ('full',   _C(r'in\s+depth'),
     r'(?i)\bin\s+(?:(?:more|greater|great|some|much)\s+)?depth\b', '特例-in depth带程度词'),
    ('search', _C(r'(?:in\s+no\s+way|not\s+in\s+any\s+way)'),
     r'(?i)\b(?:in\s+no\s+way|not\s+in\s+any\s+way)\b', '特例-in no way字面'),
    ('full',   _C(r'in\s+the\s+region\s+of\s+sth'),
     r'(?i)\bin\s+the\s+region\s+of\b', '特例-in the region of'),
    ('full',   _C(r'knock\s+sth\s+down'),
     r'(?i)\bknock\s+(?:\w+\s+){0,3}down\b', '特例-knock sth down'),
    ('search', _C(r'had\s+better\s+do\s+sth'),
     r'(?i)\b(?:i|you|_sb_|we|they)\s+(?:had|have|would)\s+better\s+(?:not\s+)?\w+(?:\s+\w+){0,3}\b', '特例-had better归一化'),
    ('search', _C(r'I\s+only\s+(?:hope|wish)'),
     r'(?i)\bi\s+only\s+(?:hope|wish)(?:\s+that)?\b', '特例-I only hope/wish拆分'),
    ('full',   _C(r'lean\s+on\s+sb'),
     r'(?i)\b(?:(?:lean|leans|leaned|leant)\s+on\s+(?:_sb_|you|i|\w+(?:\s+\w+){0,2})|(?:be\s+)?(?:leaned|leant)\s+on)\b', '特例-lean on sb被动'),
    ('search', _C(r'make\s+no\s+difference|not\s+make\s+any\s+difference'),
     r'(?i)\b(?:make\s+no\s+difference|(?:do\s+it\s+)?make\s+any\s+difference|will\s+not\s+make\s+any\s+difference|not\s+make\s+any\s+difference)\b', '特例-make difference拆分'),
    ('search', _C(r'No\s+chance|Not\s+a\s+chance'),
     r'(?i)\b(?:no\s+chance|not\s+a\s+chance)\b', '特例-no chance拆分'),
    ('full',   _C(r'lose\s+sleep\s+over\s+something'),
     r'(?i)\blose\s+(?:any\s+)?sleep\s+over\s+(?:it|this|that|something|anything|\w+(?:\s+\w+){0,2})\b', '特例-lose sleep over可带any'),
    ('full',   _C(r'muddle\s+sth\s+up'),
     r'(?i)\bmuddle\s+(?:(?:\w+(?:\s+\w+){0,3}\s+up)|(?:up\s+\w+(?:\s+\w+){0,3}))\b', '特例-muddle up顺序'),
    ('full',   _C(r'not\s+be\s+sb\'s\s+type'),
     r'(?i)\b(?:_sb_|i|you|we|they)?\s*(?:be\s+)?not\s+(?:(?:really|exactly|quite|at\s+all)\s+)?your\s+type\b', '特例-not sb type插入副词'),
    ('full',   _C(r'not\s+be\s+on\s+speaking\s+terms'),
     r'(?i)\b(?:be\s+)?not\s+(?:even\s+)?on\s+speaking\s+terms(?:\s+with\s+(?:_sb_|\w+(?:\s+\w+){0,2}))?\b', '特例-not on speaking terms'),
    ('full',   _C(r'not\s+be\s+up\s+to\s+much'),
     r'(?i)\b(?:(?:be\s+)?not|do\s+not\s+look)\s+up\s+to\s+much\b', '特例-not up to much'),
    ('search', _C(r'not\s+be\s+cut\s+out'),
     r'(?i)\b(?:be\s+)?not\s+(?:(?:really|quite)\s+)?cut\s+out\s+(?:to\s+be|for)\s+\w+(?:\s+\w+){0,2}\b', '特例-not cut out to be/for'),
    ('full',   _C(r'pull\s+strings'),
     r'(?i)\bpull\s+(?:(?:a|the|some|few|a\s+few|your)\s+)?strings?\b', '特例-pull strings带数量词'),
    ('search', _C(r'not\s+have\s+(?:a\s+clue|the\s+faintest\s+idea)'),
     r'(?i)\b(?:(?:do|does|did|have|has|had|will|would)\s+not\s+have|have\s+not|have\s+no|(?:do|does|did)\s+not\s+have|get\s+no)\s+(?:a\s+clue|the\s+faintest\s+idea|any\s+idea)\b', '特例-not have clue/idea'),
    ('search', _C(r'resort\s+to'),
     r'(?i)\bresort\s+to\s+\w+(?:\s+\w+){0,3}\b', '特例-resort to sth/doing'),
    ('full',   _C(r'resort\s+to\s+doing\s+sth'),
     r'(?i)\bresort\s+to\s+\w+(?:\s+\w+){0,3}\b', '特例-resort to sth/doing'),
    ('search', _C(r'satisfy\s+(?:conditions|needs|requirements)'),
     r'(?i)\bsatisfy\s+(?:(?:all|any|some|your|the|these|those)\s+){0,2}(?:conditions|needs|requirements)\b', '特例-satisfy条件/需求带限定'),
    ('full',   _C(r'set\s+a\s+record'),
     r'(?i)\bset\s+(?:a|the)?\s*(?:\w+\s+){0,2}records?\b', '特例-set record带修饰'),
    ('full',   _C(r'set\s+an\s+example'),
     r'(?i)\bset\s+(?:a|an|the)?\s*(?:\w+\s+){0,2}examples?(?:\s+(?:to|for)\s+\w+(?:\s+\w+){0,3})?\b', '特例-set example带修饰'),
    ('full',   _C(r'shed\s+tears'),
     r'(?i)\bshed\s+(?:(?:a|few|a\s+few|some|many|so\s+many)\s+){0,2}tears\b', '特例-shed tears数量词'),
    ('search', _C(r'sound\s+(?:angry|happy|rude|depressed|excited|relaxed)'),
     r'(?i)\bsound\s+(?:(?:very|so|quite|really)\s+|at\s+your\s+most\s+)?(?:angry|happy|rude|depressed|excited|relaxed)\b', '特例-sound情绪形容词补变体'),
    ('search', _C(r'sparkling\s+(?:water|wine)|sparkle\s+(?:water|wine)'),
     r'(?i)\b(?:sparkling|sparkle)\s+(?:water|wine)\b', '特例-sparkling归一化'),
    ('search', _C(r'scare\s+the\s+(?:hell|life|living\s+daylights)'),
     r'(?i)\b(?:scare|scar)\s+the\s+(?:hell|life|living\s+daylights)\s+out\s+of\s+(?:_sb_|you|i|each\s+\w+|\w+(?:\s+\w+){0,2})\b', '特例-scare out of sb归一化'),
    ('search', _C(r'sell\s+(?:for|at)\s+sth'),
     r'(?i)\b(?:be\s+)?sell\s+(?:for|at)\s+(?:[$£€¥]?\d+(?:\.\d+)?|\w+(?:\s+\w+){0,2})\b', '特例-sell for/at金额'),
    ('search', _C(r'spring\s+(?:back|forward|out|open|onto|to)'),
     r'(?i)\bspring\s+(?:back|forward|out|open|onto\s+\w+(?:\s+\w+){0,2}|to\s+your\s+feet)\b', '特例-spring方向/介词'),
    ('search', _C(r'stand\s+up\s+sb|stand\s+sb\s+up'),
     r'(?i)\b(?:stand\s+up\s+(?:_sb_|\w+(?:\s+\w+){0,2})|stand\s+(?:_sb_|\w+(?:\s+\w+){0,2})\s+up|(?:be\s+)?stand\s+up)\b', '特例-stand up sb被动'),

    # 开放枚举补项 + 中间修饰词插入（来自剩余 bad case A/B 类）
    ('search', _C(r'a\s+fair\s+(?:amount|distance|size|bit)'),
     r'(?i)\ba\s+fair\s+(?:amount|distance|size|bit)\b', '特例-a fair枚举补项'),
    ('full',   _C(r'a\s+sheet\s+of\s+(?:paper|glass)'),
     r'(?i)\ba\s+sheet\s+of\s+(?:\w+\s+){0,2}(?:paper|glass)\b', '特例-sheet of带修饰'),
    ('search', _C(r'all\s+the\s+(?:better|easier|more)'),
     r'(?i)\ball\s+the\s+(?:(?:better|easier)|more\s+\w+)\b', '特例-all the more/better枚举'),
    ('search', _C(r'an\s+isolated\s+(?:case|event|example|incident)'),
     r'(?i)\ban\s+isolated\s+(?:case|event|example|incident)\b', '特例-isolated枚举补项'),
    ('search', _C(r'assume\s+(?:control|power|responsibility|the\s+role)'),
     r'(?i)\bassume\s+(?:control|power|responsibility|the\s+role\s+of\s+\w+(?:\s+\w+){0,3})\b', '特例-assume枚举补项'),
    ('search', _C(r'attach\s+(?:importance|value)'),
     r'(?i)\battach\s+(?:(?:too|very|so|much)\s+){0,3}(?:importance|value)\s+to\b', '特例-attach importance插入修饰'),
    ('search', _C(r'attract\s+(?:attention|interest)'),
     r'(?i)\battract\s+(?:(?:a|the|some|much|lot|lots|a\s+lot\s+of)\s+){0,3}(?:attention|interest)\b', '特例-attract attention插入数量'),
    ('search', _C(r'be\s+bursting\s+with|burst\s+with'),
     r'(?i)\b(?:be\s+)?burst\s+(?:with|over\s+with)\s+(?:confidence|joy|pride|excitement|enthusiasm)\b', '特例-burst/bubble情绪枚举'),
    ('search', _C(r'be\s+overcome\s+by'),
     r'(?i)\b(?:be\s+)?overcome\s+by\s+(?:excitement|fear|sadness|emotion)\b', '特例-overcome by枚举补项'),
    ('search', _C(r'bear\s+(?:a|no)\s+(?:resemblance|relation)'),
     r'(?i)\bbear\s+(?:a|no)\s+(?:\w+\s+){0,2}(?:resemblance|relation)\s+to\b', '特例-bear resemblance插入修饰'),
    ('search', _C(r'breed\s+(?:contempt|ignorance|violence)'),
     r'(?i)\bbreed\s+(?:contempt|ignorance|violence)\b', '特例-breed枚举补项'),
    ('search', _C(r'bubble(?:\s+over)?\s+with'),
     r'(?i)\bbubble(?:\s+over)?\s+with\s+(?:confidence|enthusiasm|excitement)\b', '特例-bubble枚举补项'),
    ('search', _C(r'burning\s+(?:ambition|desire)'),
     r'(?i)\b(?:burning|burn)\s+(?:ambition|desire)\b', '特例-burning归一化'),
    ('search', _C(r'call\s+(?:an?|the)\s+(?:election|meeting)'),
     r'(?i)\bcall\s+(?:an?|the)\s+(?:\w+\s+){0,2}(?:election|meeting)\b', '特例-call meeting插入修饰'),
    ('search', _C(r'comparative\s+(?:comfort|freedom|silence|calm)'),
     r'(?i)\bcomparative\s+(?:comfort|freedom|silence|calm)\b', '特例-comparative枚举补项'),
    ('search', _C(r'defy\s+(?:belief|description|explanation)'),
     r'(?i)\bdef(?:y|ies)\s+(?:belief|description|explanation)\b', '特例-defy词形'),
    ('search', _C(r'deliver\s+(?:an?|the)\s+(?:speech|talk)'),
     r'(?i)\bdeliver\s+(?:an?|the)\s+(?:\w+\s+){0,2}(?:speech|talk)\b', '特例-deliver speech插入修饰'),
    ('search', _C(r'derive\s+(?:comfort|pleasure)'),
     r'(?i)\bderive\s+(?:\w+\s+){0,2}(?:comfort|pleasure)\s+from\b', '特例-derive pleasure插入修饰'),
    ('search', _C(r'do\s+(?:damage|harm)'),
     r'(?i)\bdo\s+(?:(?:a|the|some|much|lot|lots|a\s+lot\s+of)\s+){0,3}(?:\w+\s+){0,2}(?:damage|harm)\b', '特例-do damage插入数量'),
    ('search', _C(r'establish\s+(?:communication|relations)'),
     r'(?i)\bestablish\s+(?:\w+\s+){0,2}(?:communication|relations)\b', '特例-establish relations插入修饰'),
    ('search', _C(r'fill\s+sb\s+with'),
     r'(?i)\bfill\s+(?:_sb_|you|i|\w+(?:\s+\w+){0,2})\s+with\s+(?:anger|joy|pride|fear)\b', '特例-fill sb with枚举补项'),

    # 中段低风险项：开放枚举补项 / 修饰词插入 / 可分短语动词顺序 / 被动结构
    ('search', _C(r'filter\s+(?:down|through|out|in)'),
     r'(?i)\bfilter\s+(?:down|through|out|in)\b', '特例-filter枚举补项'),
    ('full',   _C(r'fix\s+sth\s+up'),
     r'(?i)\bfix\s+(?:(?:\w+(?:\s+\w+){0,3}\s+up)|(?:up\s+\w+(?:\s+\w+){0,3}))\b', '特例-fix up顺序'),
    ('search', _C(r'follow\s+(?:a|the)\s+(?:road|path)'),
     r'(?i)\bfollow\s+(?:a|the|this|that|your)?\s*(?:\w+\s+){0,2}(?:road|path)\b', '特例-follow road修饰'),
    ('search', _C(r'fulfil\s+(?:an?\s+)?(?:ambition|dream|goal|criteria|requirements|qualifications)'),
     r'(?i)\bfulfil\s+(?:(?:an?|the|your|all|certain|some)\s+){0,2}(?:\w+\s+){0,2}(?:ambitions?|dreams?|goals?|criteria|requirements|qualifications)(?:\s+to\s+\w+(?:\s+\w+){0,3})?\b', '特例-fulfil枚举/修饰'),
    ('search', _C(r'get\s+(?:cancer|flu|cold)'),
     r'(?i)\bget\s+(?:(?:a|another|the)\s+)?(?:cancer|flu|cold)\b', '特例-get illness枚举补项'),
    ('search', _C(r'give\s+(?:an?|the)\s+(?:performance|speech)'),
     r'(?i)\bgive\s+(?:an?|the)\s+(?:\w+\s+){0,2}(?:performance|speech)\b', '特例-give speech修饰'),
    ('search', _C(r'keep\s+(?:notes|records|a\s+record)'),
     r'(?i)\bkeep\s+(?:(?:an?|the|your)\s+)?(?:notes|records|record)(?:\s+of\b)?', '特例-keep records单复数'),
    ('full',   _C(r'knock\s+sb\s+out'),
     r'(?i)\b(?:(?:knock\s+(?:_sb_|\w+(?:\s+\w+){0,2})\s+out)|(?:be\s+)?knock\s+out)\b', '特例-knock sb out被动'),
    ('search', _C(r'mount\s+(?:an?|the)\s+(?:campaign|challenge|protest)'),
     r'(?i)\bmount\s+(?:an?|the)\s+(?:\w+\s+){0,2}(?:campaign|challenge|protest)\b', '特例-mount protest修饰'),
    ('search', _C(r'nothing\s+ventured'),
     r'(?i)\bnothing\s+venture(?:d)?\s*,?\s+nothing\s+gain(?:ed)?\b', '特例-nothing ventured归一化'),
    ('search', _C(r'overflow\s+with'),
     r'(?i)\boverflow\s+with\s+(?:confidence|happiness|love|pride)\b', '特例-overflow枚举补项'),
    ('search', _C(r'owe\s+(?:your|much|all|part).*\s+to'),
     r'(?i)\bowe\s+(?:(?:your|its|much|all|part|some)\s+(?:of\s+)?){0,3}(?:existence|success)\s+to\b', '特例-owe success插入'),
    ('search', _C(r'place\s+(?:an?\s+)?(?:advertisement|advert|order)'),
     r'(?i)\bplace\s+(?:an?|the)\s+(?:advertisement|advert|order)\b', '特例-place advert补项'),
    ('search', _C(r'place\s+(?:emphasis|importance)'),
     r'(?i)\bplace\s+(?:(?:a|the|some|lot|a\s+lot\s+of|much)\s+){0,3}(?:emphasis|importance)\s+on\b', '特例-place importance修饰'),
    ('search', _C(r'pose\s+(?:a\s+)?(?:danger|problem|threat)'),
     r'(?i)\bpose\s+(?:an?|the)?\s*(?:\w+\s+){0,2}(?:dangers?|problems?|threats?)\b', '特例-pose threat修饰复数'),
    ('search', _C(r'prospective\s+(?:buyers|employers|parents|students)'),
     r'(?i)\bprospective\s+(?:buyers|employers|parents|students)\b', '特例-prospective枚举补项'),
    ('search', _C(r'realize\s+(?:an?\s+)?(?:ambition|dream|goal)'),
     r'(?i)\breali[sz]e\s+(?:(?:an?|the|your|all|some)\s+){0,2}(?:ambitions?|dreams?|goals?)\b', '特例-realize ambition修饰复数'),
    ('search', _C(r'sb\'s\s+(?:attention|mind|thoughts).*wander'),
     r'(?i)\b(?:your|_sb_)\s+(?:attention|mind|thoughts)\s+(?:start\s+to\s+)?wander\b', '特例-thoughts wander插入'),
    ('search', _C(r'set\s+(?:guidelines|standards)'),
     r'(?i)\bset\s+(?:\w+\s+){0,2}(?:guidelines|standards)\b', '特例-set standards修饰'),
    ('full',   _C(r'sketch\s+sth\s+out'),
     r'(?i)\bsketch\s+(?:(?:\w+(?:\s+\w+){0,3}\s+out)|(?:out\s+\w+(?:\s+\w+){0,3}))\b', '特例-sketch out顺序'),
    ('search', _C(r'sneak\s+sth\s+(?:into|out\s+of|through)'),
     r'(?i)\bsneak\s+\w+(?:\s+\w+){0,3}\s+(?:into|out\s+of|through)\s+\w+(?:\s+\w+){0,3}\b', '特例-sneak介词结构'),
    ('search', _C(r'stage\s+(?:an?|the)\s+(?:concert|show)'),
     r'(?i)\b(?:stage|stag)\s+(?:an?|the)\s+(?:\w+\s+){0,2}(?:concert|show)\b', '特例-stage词形/修饰'),
    ('search', _C(r'take\s+sth\s+into\s+consideration'),
     r'(?i)\btake\s+(?:(?:\w+(?:\s+\w+){0,3}\s+into\s+consideration)|(?:into\s+consideration\s+\w+(?:\s+\w+){0,5}))\b', '特例-take into consideration顺序'),
    ('search', _C(r'take\s+sth\s+on\s+board'),
     r'(?i)\btake\s+(?:(?:\w+(?:\s+\w+){0,4}\s+on\s+board)|(?:on\s+board\s+\w+(?:\s+\w+){0,5}))\b', '特例-take on board顺序'),

    # 末段低风险项：枚举补项 / 被动 / 拼接拆分兜底
    ('search', _C(r'too\s+(?:small|hard|much|big)'),
     r'(?i)\btoo\s+(?:small|hard|much|big)\b', '特例-too枚举补项'),
    ('search', _C(r'wield\s+(?:influence|power)'),
     r'(?i)\bwield\s+(?:(?:a|the|some|much|lot|a\s+lot\s+of)\s+){0,3}(?:influence|power)(?:\s+over\b)?', '特例-wield power修饰'),
    ('search', _C(r'win\s+(?:approval|respect|support)'),
     r'(?i)\bwin\s+(?:the\s+|your\s+)?(?:approval|respect|support)(?:\s+of\b)?', '特例-win support of'),
    ('full',   _C(r'spring\s+to\s+mind'),
     r'(?i)\bspring\s+(?:\w+\s+){0,2}to\s+mind\b', '特例-spring to mind副词插入'),
    ('search', _C(r'think\s+highly\s+of|to\s+speak/think\s+highly'),
     r'(?i)\b(?:(?:think|speak)\s+(?:very\s+)?highly\s+of|(?:be\s+)?(?:very\s+)?highly\s+thought\s+of)\b', '特例-think highly被动'),
    ('search', _C(r'(?:the\s+)?most\s+(?:attractive|important|popular|beautiful|famous)'),
     r'(?i)\b(?:the\s+)?most\s+(?:attractive|important|popular|beautiful|famous)\b', '特例-most形容词补项'),
    ('search', _C(r'(?:artistically|technically|academically|creatively)\s+inclined'),
     r'(?i)\b(?:artistically|technically|academically|creatively)\s+inclined\b', '特例-inclined副词补项'),
    ('search', _C(r'broken\s+(?:English|Spanish|French)'),
     r'(?i)\bbroken\s+(?:english|spanish|french)\b', '特例-broken language补项'),
    ('search', _C(r'scare\s+(?:sb|sth).*away|scare\s+(?:sb|sth).*off'),
     r'(?i)\b(?:scare|scar)\s+(?:(?:_sb_|\w+(?:\s+\w+){0,3})\s+)?(?:away|off)\s*(?:_sb_|\w+(?:\s+\w+){0,3})?\b', '特例-scare away/off'),
    ('search', _C(r'cut\s+off\s+(?:sb|sth)|cut\s+(?:sb|sth)\s+off'),
     r'(?i)\b(?:cut\s+off\s+(?:_sb_|\w+(?:\s+\w+){0,3})|cut\s+(?:_sb_|\w+(?:\s+\w+){0,3})\s+off|(?:be\s+)?cut\s+off(?:\s+(?:by|from)\b)?)', '特例-cut off被动'),
    ('search', _C(r'devote\s+sth\s+to'),
     r'(?i)\b(?:devote\s+\w+(?:\s+\w+){0,3}\s+to|(?:be\s+)?devote\s+to)\b', '特例-devote被动'),
    ('search', _C(r'send\s+(?:shivers|a\s+shiver)\s+down\s+your\s+spine'),
     r'(?i)\bsend\s+(?:shivers|a\s+shiver)\s+down\s+your\s+spine\b', '特例-send shivers拆分'),
    ('search', _C(r'in\s+this\s+respect|in\s+many\s+respects'),
     r'(?i)\b(?:in\s+this\s+respect|in\s+many\s+respects)\b', '特例-respect拆分'),
    ('search', _C(r'beyond\s+your\s+control|out\s+of\s+control'),
     r'(?i)\b(?:beyond\s+your\s+control|out\s+of\s+control)\b', '特例-control拆分'),
    ('search', _C(r'in\s+stock|out\s+of\s+stock'),
     r'(?i)\b(?:in\s+stock|out\s+of\s+stock)\b', '特例-stock拆分'),
    ('search', _C(r'keep\s+your\s+fingers\s+crossed|cross\s+your\s+fingers'),
     r'(?i)\b(?:keep\s+your\s+fingers\s+cross(?:ed)?|cross\s+your\s+fingers)\b', '特例-fingers crossed拆分'),

    # do up sth / do sth up
    ('full',   _C(r'do\s+up\s+sth'),   r'(?i)\bdo\s+up\s+\w+(?:\s+\w+){0,2}\b', '特例-do up sth'),
    ('full',   _C(r'do\s+sth\s+up'),   r'(?i)\bdo\s+\w+(?:\s+\w+){0,2}\s+up\b', '特例-do sth up'),

    # class sb/sth as sth：class + sth + as 在5词内
    ('prefix', _C(r'class\s+'),
     r'(?i)\bclass\s+\w+(?:\s+\w+){0,3}\s+as\b', '特例-class...as'),

    # take in sth / take sth in
    ('full',   _C(r'take\s+in\s+sth'), r'(?i)\btake\s+in\s+\w+(?:\s+\w+){0,2}\b', '特例-take in sth'),
    ('full',   _C(r'take\s+sth\s+in'), r'(?i)\btake\s+\w+(?:\s+\w+){0,2}\s+in\b', '特例-take sth in'),

    ('full',   _C(r'of\s+course\s+not'), r'(?i)\bof\s+course\s+not\b', '特例-of course not字面'),
    ('full',   _C(r'kind\s+of'),         r'(?i)\bkind\s+of\b',         '特例-kind of字面'),

    # a hand / a touch：冠词可选会撞 on the other hand / touch pads，固定两词
    ('full',   _C(r'a\s+hand'),        r'(?i)\ba\s+hand\b',  '特例-a hand字面'),
    ('full',   _C(r'a\s+touch'),       r'(?i)\ba\s+touch\b', '特例-a touch字面'),

    # as ... as：收紧比较结构，避免跨太长
    ('full',   _C(r'as\s+\.\.\.\s+as'),
     r'(?i)\bas\s+(?!(?:far|long|soon|well)\b)\w+(?:\s+\w+){0,3}\s+as\b',
     '特例-as...as限4词'),

    # for all（"尽管"义）：排除字面"为所有…of/复数"
    ('full',   _C(r'for\s+all'),
     r'(?i)\bfor\s+all\b(?!\s+(?:of\b|the\b|_sb_\b|you\b|\w+s\b))', '特例-for all尽管义'),

    # have sth on（"穿着"义）：排除 on 后的时间词
    ('full',   _C(r'have\s+sth\s+on'),
     r'(?i)\bhave\s+\w+(?:\s+\w+)?\s+on\b'
     r'(?!\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|'
     r'day|days|week|weeks|month|months|morning|afternoon|evening|night|'
     r'time|the\s+\w+day)\b)', '特例-have sth on穿着义'),

    ('full',   _C(r'not\s+a'),   r'(?i)\bnot\s+a\b',   '特例-not a字面'),
    ('full',   _C(r'not\s+one'), r'(?i)\bnot\s+one\b', '特例-not one字面'),

    # from ... to ...：中间最多2词
    ('full',   _C(r'from\s+\.\.\.\s+to\s+\.\.\.'),
     r'(?i)\bfrom\s+\w+(?:\s+\w+)?\s+to\b', '特例-from...to...限2词'),

    # look upon sb/sth as sth
    ('prefix', _C(r'look\s+upon'),
     r'(?i)\blook\s+upon\s+\w+(?:\s+\w+){0,3}\s+as\b', '特例-look upon sth as'),

    # place sth in/on
    ('full',   _C(r'place\s+sth\s+in'),
     r'(?i)\bplace\s+\w+(?:\s+\w+){0,2}\s+in\b', '特例-place sth in'),
    ('full',   _C(r'place\s+sth\s+on'),
     r'(?i)\bplace\s+\w+(?:\s+\w+){0,2}\s+on\b', '特例-place sth on'),

    # be a bad/good influence (on sb)
    ('prefix', _C(r'(?:be\s+a\s+)?(?:bad|good)\s+influence'),
     r'(?i)\b(?:bad|good)\s+influence\b', '特例-bad/good influence'),

    # somewhere around/between：swh 展开过宽，限为数字/量词前缀或 somewhere 字面
    ('full',   _C(r'somewhere\s+around'),
     r'(?i)\b(?:somewhere\s+around|(?:\d+(?:\.\d+)?|a\s+few|about)\s+around)\b', '特例-somewhere around'),
    ('full',   _C(r'somewhere\s+between'),
     r'(?i)\b(?:somewhere\s+between|(?:\d+|a\s+few|about)\s+between)\b', '特例-somewhere between'),

    # serve (a/the) purpose：统一成一条规则
    ('full',   _C(r'serve\s+(?:a|the)\s+purpose'),
     r'(?i)\bserve\s+(?:a|an|the)(?:\s+\w+){0,2}\s+purposes?\b', '特例-serve the purpose'),

    ('full',   _C(r'something\s+like'),         r'(?i)\bsomething\s+like\b', '特例-something like字面'),
    ('full',   _C(r'something\s+of\s+a\s+sth'), r'(?i)\bsomething\s+of\s+a\b', '特例-something of a字面'),
]


def match_special_case(phrase: str):
    """命中特例返回 (正则, 备注)，否则 None。按 SPECIAL_CASES 顺序匹配。"""
    stripped = phrase.strip()
    for rule in SPECIAL_CASES:
        if callable(rule):
            res = rule(phrase)
        else:
            kind, rx, out, note = rule
            target = stripped
            fn = rx.fullmatch if kind == 'full' else (rx.match if kind == 'prefix' else rx.search)
            res = (out, note) if fn(target) else None
        if res is not None:
            return res
    return None
