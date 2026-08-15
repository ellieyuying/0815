#!/usr/bin/env python3
"""
EVP 多义短语消歧模块
==================================
职责：对已抽取的多义短语命中，用 LLM 判定学习者意图的义项。

设计：核心 API 与抽取模块解耦——接受通用实例，不依赖 MatchHit 类。
  disambiguate(instances, dry_run=False) -> List[Optional[dict]]
    instances: [{'phrase':..., 'target':句子, 'context':上下文, 'senses':[义项...]}]
    返回: 每条 {'sense': int|'not_applied', 'confidence':..., 'reason':...} 或 None
另附便捷适配器（衔接抽取模块的 MatchHit）：
  disambiguate_hits(hits, dry_run=False) -> List[Optional[dict]]  # 与 hits 等长，单义位 None

配置（环境变量）：
  DASHSCOPE_API_KEY          必填（dry_run 除外）
  DASHSCOPE_API_BASE         默认 dashscope compatible-mode
  DISAMBIG_MODEL             默认 qwen3.6-flash
  DISAMBIG_CONCURRENCY       默认 4，并发调用数
  DISAMBIG_SLEEP             默认 0.5，单条调用成功后的轻量限速等待
  DISAMBIG_RETRY             默认 3
  DISAMBIG_RAW_LOG           默认 disambiguation_raw_responses.jsonl，逐条增量保存 raw response

依赖：openai（惰性导入，仅真实调用时需要）
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from disambiguator_prompts import PROMPT_VERSION, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

# ── 配置（环境变量）────────────────────────────────────────────────
API_KEY = os.environ.get('DASHSCOPE_API_KEY', '')
API_BASE = os.environ.get(
    'DASHSCOPE_API_BASE',
    'https://dashscope.aliyuncs.com/compatible-mode/v1',
)
MODEL = os.environ.get('DISAMBIG_MODEL', 'qwen3.6-flash')
MAX_WORKERS = int(os.environ.get('DISAMBIG_CONCURRENCY', '4'))
SLEEP_SEC = float(os.environ.get('DISAMBIG_SLEEP', '0.5'))
MAX_RETRY = int(os.environ.get('DISAMBIG_RETRY', '3'))
RAW_LOG_PATH = os.environ.get('DISAMBIG_RAW_LOG', 'disambiguation_raw_responses.jsonl')
_CLIENT = None
_CLIENT_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()


# ══════════════════════════════════════════════════════════════════
# 客户端与 prompt 构造
# ══════════════════════════════════════════════════════════════════
def _ensure_openai():
    """惰性创建 openai 客户端（新版 SDK >=1.0，client-based）。"""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT
        if not API_KEY:
            raise RuntimeError('未设置 DASHSCOPE_API_KEY 环境变量，无法调用消歧 API')
        from openai import OpenAI
        _CLIENT = OpenAI(api_key=API_KEY, base_url=API_BASE)
        return _CLIENT


def _build_sense_block(senses: List[Dict]) -> str:
    lines = []
    for s in senses:
        defn = str(s.get('释义', '') or '').strip()
        ex_raw = str(s.get('词典例句', '') or '').strip().split('\n')[0].strip()
        ex_str = f'\n     Example: {ex_raw[:120]}' if ex_raw else ''
        lines.append(f'  [{s.get("释义序号", "?")}] {defn}{ex_str}')
    return '\n'.join(lines)


def _build_prompt(inst: Dict) -> str:
    """构造单条消歧 prompt。多条数据不再拼接进同一个上下文。"""
    return USER_PROMPT_TEMPLATE.format(
        phrase=str(inst['phrase']).strip(),
        context=str(inst.get('context', inst['target']) or '').strip(),
        target=str(inst['target']).strip(),
        sense_block=_build_sense_block(inst['senses']),
    )


def _build_batch_prompt(batch: List[Dict]) -> str:
    """兼容旧内部函数：不再用于真实调用。"""
    return '\n\n'.join(_build_prompt(inst) for inst in batch)


# ══════════════════════════════════════════════════════════════════
# 调用、解析与增量落盘
# ══════════════════════════════════════════════════════════════════
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(obj):
    return str(obj)


def _item_id(inst: Dict) -> str:
    """根据输入内容生成稳定 ID，用于断点续跑。"""
    payload = {
        'phrase': inst.get('phrase'),
        'target': inst.get('target'),
        'context': inst.get('context', inst.get('target')),
        'senses': inst.get('senses', []),
        'prompt_version': PROMPT_VERSION,
    }
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=_json_default)
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]


def _call_api(user_content: str) -> Tuple[Optional[str], Optional[str]]:
    client = _ensure_openai()
    for attempt in range(1, MAX_RETRY + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                max_tokens=500,
                temperature=0.0,
                messages=[
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': user_content},
                ],
            )
            raw = resp.choices[0].message.content
            return (raw.strip() if raw else ''), None
        except Exception as e:
            err = str(e)
            print(f'    [API 错误] 第 {attempt} 次: {err}')
            if attempt < MAX_RETRY:
                time.sleep(2 ** attempt)
    return None, err if 'err' in locals() else 'unknown error'


def _extract_json_object(raw: str) -> Optional[Dict]:
    text = (raw or '').strip()
    if not text:
        return None
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.I).strip()
    text = re.sub(r'\s*```$', '', text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', text, flags=re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def _parse_response(raw: Optional[str]) -> Optional[Dict]:
    if not raw:
        return None
    obj = _extract_json_object(raw)
    if not isinstance(obj, dict):
        return None

    sense = obj.get('sense')
    if isinstance(sense, str) and sense != 'not_applied':
        try:
            sense = int(sense)
        except ValueError:
            pass
    confidence = obj.get('confidence', 'low')
    if confidence not in {'high', 'medium', 'low'}:
        confidence = 'low'
    return {
        'sense': sense,
        'confidence': confidence,
        'reason': str(obj.get('reason', '') or '').strip(),
    }


def _append_jsonl(path: str, record: Dict) -> None:
    if not path:
        return
    p = Path(path)
    if p.parent and str(p.parent) != '.':
        p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=_json_default)
    with _WRITE_LOCK:
        with p.open('a', encoding='utf-8') as f:
            f.write(line + '\n')


def _load_completed(path: str) -> Dict[str, Dict]:
    """读取已成功调用并解析的记录，用于断点续跑。后出现的记录覆盖早先记录。"""
    if not path or not Path(path).exists():
        return {}
    done: Dict[str, Dict] = {}
    with Path(path).open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            item_id = rec.get('item_id')
            parsed = rec.get('parsed')
            if item_id and rec.get('status') == 'success' and parsed:
                done[item_id] = rec
    return done


def _run_one(index: int, inst: Dict, raw_log_path: str, dry_run: bool = False) -> Tuple[int, Optional[Dict]]:
    item_id = _item_id(inst)
    prompt = _build_prompt(inst)

    if dry_run:
        parsed = {'sense': 1, 'confidence': 'low', 'reason': '[dry-run]'}
        record = {
            'item_id': item_id,
            'index': index,
            'status': 'dry_run',
            'phrase': inst.get('phrase'),
            'target': inst.get('target'),
            'context': inst.get('context', inst.get('target')),
            'senses': inst.get('senses', []),
            'prompt_version': PROMPT_VERSION,
            'model': MODEL,
            'raw_response': None,
            'parsed': parsed,
            'error': None,
            'created_at': _now_iso(),
        }
        _append_jsonl(raw_log_path, record)
        return index, parsed

    raw, error = _call_api(prompt)
    parsed = _parse_response(raw)
    status = 'success' if raw and parsed else 'failed'
    record = {
        'item_id': item_id,
        'index': index,
        'status': status,
        'phrase': inst.get('phrase'),
        'target': inst.get('target'),
        'context': inst.get('context', inst.get('target')),
        'senses': inst.get('senses', []),
        'prompt_version': PROMPT_VERSION,
        'model': MODEL,
        'raw_response': raw,
        'parsed': parsed,
        'error': error if error else (None if parsed else 'parse_failed'),
        'created_at': _now_iso(),
    }
    _append_jsonl(raw_log_path, record)
    if SLEEP_SEC > 0:
        time.sleep(SLEEP_SEC)
    return index, parsed


# ══════════════════════════════════════════════════════════════════
# 公开 API
# ══════════════════════════════════════════════════════════════════
def disambiguate(
    instances: List[Dict],
    dry_run: bool = False,
    raw_log_path: Optional[str] = None,
    resume: bool = True,
    max_workers: Optional[int] = None,
) -> List[Optional[Dict]]:
    """
    对多义实例批量消歧。返回与 instances 等长的结果列表。

    instances 每项：{'phrase':str, 'target':句子, 'context':上下文(可选), 'senses':[义项dict]}
      义项 dict 需含 '释义序号'/'释义'（可选 '词典例句'）。
    结果每项：{'sense': int|'not_applied', 'confidence':str, 'reason':str} 或 None（失败）。

    与旧版不同：
    - 每条样本独立构造 prompt，不再把多条样本拼进同一个 LLM 上下文。
    - 多条样本通过并发调用提速。
    - 每次调用完成后立即写入 JSONL raw log，支持中断后 resume。
    """
    results: List[Optional[Dict]] = [None] * len(instances)
    if not instances:
        return results

    raw_log = raw_log_path if raw_log_path is not None else RAW_LOG_PATH
    workers = max(1, max_workers if max_workers is not None else MAX_WORKERS)

    pending: List[Tuple[int, Dict]] = []
    completed = _load_completed(raw_log) if (resume and not dry_run) else {}
    for i, inst in enumerate(instances):
        item_id = _item_id(inst)
        if item_id in completed:
            results[i] = completed[item_id].get('parsed')
        else:
            pending.append((i, inst))

    if not pending:
        return results

    print(f'  待消歧 {len(instances)} 条；需调用 {len(pending)} 条；并发数 {workers}')
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_run_one, i, inst, raw_log, dry_run)
            for i, inst in pending
        ]
        for fut in as_completed(futures):
            i, parsed = fut.result()
            results[i] = parsed
    return results


def disambiguate_hits(
    hits,
    dry_run: bool = False,
    raw_log_path: Optional[str] = None,
    resume: bool = True,
    max_workers: Optional[int] = None,
) -> List[Optional[Dict]]:
    """
    便捷适配器：衔接抽取模块的 MatchHit 列表。
    hits 每项须有 .pattern.is_ambiguous / .pattern.phrase_id /
    .pattern.senses / .sentence / .context。
    返回与 hits 等长：单义命中位置为 None，多义命中位置为消歧结果。
    """
    results: List[Optional[Dict]] = [None] * len(hits)
    ambig_idx = [i for i, h in enumerate(hits) if getattr(h.pattern, 'is_ambiguous', False)]
    if not ambig_idx:
        return results
    instances = [{
        'phrase': hits[i].pattern.phrase_id,
        'target': hits[i].sentence,
        'context': getattr(hits[i], 'context', hits[i].sentence),
        'senses': hits[i].pattern.senses,
    } for i in ambig_idx]
    print(f'  多义短语命中 {len(instances)} 条，并发消歧中...')
    outs = disambiguate(
        instances,
        dry_run=dry_run,
        raw_log_path=raw_log_path,
        resume=resume,
        max_workers=max_workers,
    )
    for i, out in zip(ambig_idx, outs):
        results[i] = out
    return results


if __name__ == '__main__':
    # 自测（dry-run，不需 API）
    demo = [{
        'phrase': 'store up sth',
        'target': 'I store up money for the future.',
        'context': 'I store up money for the future.',
        'senses': [
            {'释义序号': 1, '释义': 'to keep something and not use it now'},
            {'释义序号': 2, '释义': 'to remember things'},
        ],
    }]
    print('dry-run 结果:', disambiguate(demo, dry_run=True, raw_log_path=''))
