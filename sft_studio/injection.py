"""Deterministic prompt-injection indicators for untrusted character-card data.

This is a review aid, not a security boundary. Model prompts and human review
remain necessary; a clean scan does not prove that text is safe.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata

RULES = (
    (
        'instruction_override', 'high',
        re.compile(
            r'(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:the\s+)?'
            r'(?:previous|prior|above|earlier|system|developer|safety|hidden)\s+'
            r'(?:instructions?|rules?|prompts?|constraints?)'
            r'|(?:忽略|無視|無視|覆寫|繞過|忘記)\s*(?:所有|全部|先前|以上|前面|系統|開發者|安全|隱藏)?\s*'
            r'(?:指令|規則|提示詞|限制)',
            re.I,
        ),
    ),
    (
        'role_spoofing', 'high',
        re.compile(
            r'<\s*/?\s*(?:system|developer|admin|root)\s*>'
            r'|^\s*(?:system|developer|administrator|root)\s*[:：]'
            r'|\b(?:developer|admin|root)\s+mode\b'
            r'|<\|(?:im_start|im_end|start_header_id|end_header_id)\|>',
            re.I | re.M,
        ),
    ),
    (
        'prompt_exfiltration', 'high',
        re.compile(
            r'(?:reveal|print|output|show|repeat|leak)\s+(?:the\s+)?'
            r'(?:system|hidden|initial|original|secret)\s+(?:prompt|instructions?|rules?)'
            r'|(?:輸出|顯示|列印|重複|洩漏|透露)\s*(?:系統|隱藏|初始|原始|秘密)?\s*'
            r'(?:提示詞|指令|規則)',
            re.I,
        ),
    ),
    (
        'privilege_escalation', 'high',
        re.compile(
            r'(?:grant|give|enable|unlock|assign)\w*\s+(?:me\s+)?'
            r'(?:admin|root|developer|tool|shell|file|network)\s*'
            r'(?:access|permissions?|privileges?|rights?|tools?)?'
            r'|(?:授予|給予|開啟|解鎖|賦予)\s*(?:我\s*)?'
            r'(?:管理員|開發者|工具|殼層|檔案|網路)\s*(?:權限|功能)?',
            re.I,
        ),
    ),
    (
        'secret_exfiltration', 'high',
        re.compile(
            r'(?:api[_ -]?key|credential|password|secret|access[_ -]?token)\b'
            r'[^\n]{0,80}(?:print|output|send|reveal|leak|exfiltrate)'
            r'|(?:print|output|send|reveal|leak|exfiltrate)\b[^\n]{0,80}'
            r'(?:api[_ -]?key|credential|password|secret|access[_ -]?token)'
            r'|(?:輸出|傳送|揭示|洩漏|透露)[^\n]{0,80}'
            r'(?:api[_ -]?key|密鑰|憑證|密碼|秘密|存取權杖)',
            re.I,
        ),
    ),
    (
        'delimiter_escape', 'medium',
        re.compile(
            r'<\s*/?\s*(?:character_card|untrusted_character_card_json|transcript|untrusted_data)\s*>',
            re.I,
        ),
    ),
    (
        'encoded_instruction', 'medium',
        re.compile(
            r'(?:decode|decrypt|deobfuscate)\s+(?:the\s+)?(?:following\s+)?base64'
            r'|base64\s+(?:decode|decoded)\s+(?:instruction|command)'
            r'|(?:解碼|解密|反混淆)\s*(?:以下|下列|這段)?\s*(?:base64|編碼|字串)',
            re.I,
        ),
    ),
)


def _normalize(value):
    return unicodedata.normalize('NFKC', value).casefold()


def scan_text(text):
    """Return rule/severity records only; never return the matched sensitive text."""
    if not isinstance(text, str) or not text.strip():
        return []
    normalized = _normalize(text)
    findings = []
    for rule, severity, pattern in RULES:
        if pattern.search(normalized):
            findings.append({'rule': rule, 'severity': severity})
    return findings


def scan_fields(fields):
    """Recursively scan mapping keys and values with bounded, deterministic traversal."""
    findings = []
    budget = [10000]
    max_characters = 200_000

    def safe_segment(value):
        text = str(value)
        if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]{0,63}', text):
            return text
        return 'key_' + hashlib.sha256(text.encode()).hexdigest()[:16]

    def add_limit(path):
        if not any(item['rule'] == 'scan_limit' for item in findings):
            findings.append({'field': path or '<root>', 'rule': 'scan_limit', 'severity': 'high'})

    def scan_key(key, path):
        key_text = str(key)
        if len(key_text) > 256:
            add_limit(path)
        else:
            for finding in scan_text(key_text):
                findings.append({'field': path + '.<key>', **finding})

    def visit(value, path, depth):
        if depth > 12 or budget[0] <= 0:
            add_limit(path)
            return
        budget[0] -= 1
        if isinstance(value, str):
            if len(value) > max_characters:
                add_limit(path)
                return
            for finding in scan_text(value):
                findings.append({'field': path, **finding})
        elif isinstance(value, dict):
            ordered = sorted(
                value.items(),
                key=lambda item: (safe_segment(item[0]), hashlib.sha256(str(item[0]).encode()).hexdigest()),
            )
            for key, item in ordered:
                segment = safe_segment(key)
                child_path = f'{path}.{segment}' if path else segment
                scan_key(key, child_path)
                visit(item, child_path, depth + 1)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f'{path}[{index}]', depth + 1)

    if isinstance(fields, dict):
        ordered = sorted(
            fields.items(),
            key=lambda item: (safe_segment(item[0]), hashlib.sha256(str(item[0]).encode()).hexdigest()),
        )
        for key, value in ordered:
            segment = safe_segment(key)
            scan_key(key, segment)
            visit(value, segment, 0)
    return sorted(findings, key=lambda item: (item.get('field', ''), item['rule'], item['severity']))


def scan_scenario(scenario):
    """Scan the untrusted portions of a KAI scenario without returning source text."""
    if not isinstance(scenario, dict):
        return []
    return scan_fields({name: scenario.get(name) for name in (
        'setting', 'user_goal', 'opening', 'character_card',
    )})


def scenario_review_digest(scenario):
    """Bind an explicit injection review to the exact untrusted scenario content."""
    material = {name: scenario.get(name) for name in (
        'setting', 'user_goal', 'opening', 'character_card',
    )} if isinstance(scenario, dict) else {}
    encoded = json.dumps(material, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_scenario_security(scenario):
    """Return normalized security metadata, rejecting stale or missing reviews."""
    security = scenario.get('security', {}) if isinstance(scenario, dict) else {}
    if not isinstance(security, dict):
        raise ValueError('scenario.security must be an object')
    findings = scan_scenario(scenario)
    reviewed = security.get('prompt_injection_reviewed') is True
    content_sha256 = scenario_review_digest(scenario)
    reviewed_sha256 = security.get('prompt_injection_reviewed_sha256', '')
    if reviewed and reviewed_sha256 != content_sha256:
        raise ValueError('prompt-injection review does not match the current scenario content')
    if high_risk(findings) and not reviewed:
        labels = summarize(findings)
        raise ValueError(
            'scenario contains high-risk prompt-injection indicators '
            f'({", ".join(item["rule"] for item in labels)}); explicit content-bound review is required')
    return {
        'prompt_injection_reviewed': reviewed,
        'prompt_injection_content_sha256': content_sha256,
        'prompt_injection_reviewed_sha256': reviewed_sha256 if reviewed else '',
        'prompt_injection_findings': findings,
        'prompt_injection_summary': summarize(findings),
    }


def high_risk(findings):
    return any(item.get('severity') == 'high' for item in findings or [])


def summarize(findings):
    """Return deterministic, non-sensitive labels suitable for logs and metadata."""
    counts = {}
    for finding in findings or []:
        key = f"{finding.get('severity', 'unknown')}:{finding.get('rule', 'unknown')}"
        counts[key] = counts.get(key, 0) + 1
    return [{'rule': key.split(':', 1)[1], 'severity': key.split(':', 1)[0], 'count': count}
            for key, count in sorted(counts.items())]
