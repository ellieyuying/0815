#!/usr/bin/env python3
"""测试当前正则在例句集上的召回率，并输出三线表。

口径：
- 输入为已拆分短语表。
- 按「原始短语」分组，同一原始短语下任一拆分变体命中该组例句，即算该原始短语在该来源召回。
- 分别统计「词典例句」和「学习者例句」召回率。
- 默认用当前正则生成器重新生成正则；加 --stored 可使用表内已有正则列。

用法：
  python3 test_example_recall_0815.py --table 单义短语0815.xlsx
  python3 test_example_recall_0815.py --table 单义短语0815.xlsx --stored
"""

import argparse
import re
from collections import defaultdict

import openpyxl

from extractor import FixedPreprocessor
from evp_regex_generator import generate_regex


PRE = FixedPreprocessor()


def safe_norm(text: str) -> str:
    """归一化多条例句；失败时退回小写文本。"""
    if not text:
        return ''
    parts = []
    for sent in re.split(r'\n+', str(text)):
        sent = sent.strip()
        if not sent:
            continue
        try:
            parts.append(PRE.normalize(sent))
        except Exception:
            parts.append(sent.lower())
    return ' '.join(parts)


def any_sentence_hit(compiled, raw_text: str):
    """逐句测试是否命中；无例句返回 None。"""
    if not raw_text:
        return None
    has_sentence = False
    for sent in re.split(r'\n+', str(raw_text)):
        sent = sent.strip()
        if not sent:
            continue
        has_sentence = True
        try:
            norm = PRE.normalize(sent)
        except Exception:
            norm = sent.lower()
        if compiled.search(norm):
            return True
    return False if has_sentence else None


def pct(hit: int, total: int) -> str:
    return f'{hit / total * 100:.1f}%' if total else '—'


def three_line_table(rows):
    """输出纯文本三线表。"""
    headers = ['例句来源', '命中词条数', '有例句词条数', '召回率']
    table = [headers] + rows
    widths = [max(len(str(row[i])) for row in table) for i in range(len(headers))]

    def fmt_row(row):
        return '  '.join(str(row[i]).ljust(widths[i]) for i in range(len(headers)))

    rule_len = sum(widths) + 2 * (len(headers) - 1)
    lines = ['─' * rule_len, fmt_row(headers), '─' * rule_len]
    lines.extend(fmt_row(row) for row in rows)
    lines.append('─' * rule_len)
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='测试当前正则在例句集上的召回率，并输出三线表。')
    parser.add_argument('--table', default='单义短语0815.xlsx', help='短语表路径，默认：单义短语0815.xlsx')
    parser.add_argument('--stored', action='store_true', help='使用表内「正则表达式」列；默认使用当前生成器重新生成正则')
    args = parser.parse_args()

    wb = openpyxl.load_workbook(args.table, read_only=True)
    ws = wb.active
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    col = {name: idx for idx, name in enumerate(headers)}
    required = ['原始短语', '拆分后', '正则表达式', '词典例句', '学习者例句']
    missing = [name for name in required if name not in col]
    if missing:
        raise SystemExit(f'缺少必要列：{missing}')

    groups = defaultdict(list)
    regex_errors = 0

    for row in ws.iter_rows(min_row=2, values_only=True):
        orig = str(row[col['原始短语']] or '').strip()
        phrase = str(row[col['拆分后']] or '').strip()
        if not orig or not phrase or len(phrase.split()) < 2:
            continue

        if args.stored:
            regex = str(row[col['正则表达式']] or '').strip()
        else:
            try:
                regex, _ = generate_regex(phrase)
            except Exception:
                regex = ''

        if not regex or regex in {'None', 'nan'}:
            regex_errors += 1
            continue

        try:
            compiled = re.compile(regex)
        except re.error:
            regex_errors += 1
            continue

        dict_ex = str(row[col['词典例句']] or '').strip()
        learn_ex = str(row[col['学习者例句']] or '').strip()
        groups[orig].append({
            'regex': regex,
            'compiled': compiled,
            'dict_ex': dict_ex,
            'learn_ex': learn_ex,
            'dict_hit': any_sentence_hit(compiled, dict_ex),
            'learn_hit': any_sentence_hit(compiled, learn_ex),
        })

    dict_total = dict_hit = 0
    learn_total = learn_hit = 0

    for orig, recs in groups.items():
        has_dict = any(rec['dict_ex'] for rec in recs)
        has_learn = any(rec['learn_ex'] for rec in recs)
        group_dict_hit = any(rec['dict_hit'] for rec in recs if rec['dict_hit'] is not None)
        group_learn_hit = any(rec['learn_hit'] for rec in recs if rec['learn_hit'] is not None)

        # 斜杠词条的变体共享原始例句：若逐句未命中，则用合并后的归一化例句做一次跨变体兜底。
        if '/' in orig and (has_dict or has_learn) and not (group_dict_hit and group_learn_hit):
            dict_norm = ' '.join(safe_norm(rec['dict_ex']) for rec in recs)
            learn_norm = ' '.join(safe_norm(rec['learn_ex']) for rec in recs)
            if has_dict and not group_dict_hit:
                group_dict_hit = any(rec['compiled'].search(dict_norm) for rec in recs)
            if has_learn and not group_learn_hit:
                group_learn_hit = any(rec['compiled'].search(learn_norm) for rec in recs)

        if has_dict:
            dict_total += 1
            dict_hit += int(group_dict_hit)
        if has_learn:
            learn_total += 1
            learn_hit += int(group_learn_hit)

    rows = [
        ['词典例句', str(dict_hit), str(dict_total), pct(dict_hit, dict_total)],
        ['学习者例句', str(learn_hit), str(learn_total), pct(learn_hit, learn_total)],
    ]

    print(f'测试表：{args.table}')
    print(f'正则来源：{"表内正则" if args.stored else "当前生成器重新生成"}')
    print(f'原始短语组数：{len(groups)}')
    print(f'正则错误/缺失变体数：{regex_errors}')
    print()
    print(three_line_table(rows))


if __name__ == '__main__':
    main()
