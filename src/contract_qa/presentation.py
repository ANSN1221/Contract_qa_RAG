"""Streamlit 展示层的纯函数：便于单测固定文案与状态映射。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from contract_qa.graph import GraphResult


@dataclass(frozen=True)
class AnswerStatus:
    """状态提示的语义级别对应 Streamlit 的 success/info/warning/error。"""

    level: str
    text: str


def format_page_range(page_start: int, page_end: int) -> str:
    """单页引用不显示成「第 1-1 页」。"""
    if page_start == page_end:
        return f"第 {page_start} 页"
    return f"第 {page_start}-{page_end} 页"


def summarize_manifest(processed_dir: Path) -> str:
    """按当前 manifest 动态统计文档/条款数；缺失或损坏时返回空串由界面省略。"""
    manifest_path = Path(processed_dir) / "manifest.json"
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict) or not isinstance(data.get("documents"), list):
        return ""
    doc_count = 0
    clause_count = 0
    for item in data["documents"]:
        if not isinstance(item, dict):
            continue
        declared = item.get("clause_count")
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
            declared = 0
        written = item.get("clauses_written")
        if isinstance(written, bool) or not isinstance(written, int) or written < 0:
            written = declared
        if declared == 0 and written == 0:
            continue
        doc_count += 1
        clause_count += written
    if doc_count == 0:
        return ""
    return f"当前已索引 {doc_count} 份合同文件，共 {clause_count} 条条款。"


def answer_status(result: GraphResult) -> AnswerStatus:
    """区分真拒答、超范围与生成失败，避免把接口/解析错误说成「正确拒答」。"""
    if result.answerable:
        return AnswerStatus("success", "可回答 · 已给出引用")
    if result.route == "out_of_scope":
        return AnswerStatus("info", "超出范围：这个问题不需要查合同条款")
    if result.error:
        return AnswerStatus("error", "生成失败：模型调用或输出解析出错，不是正确的拒答。")
    return AnswerStatus("warning", "未在所给条款中找到依据（正确拒答）")
