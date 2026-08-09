#!/usr/bin/env python3
"""Insert an experiment-to-script implementation audit into a Word design document.

The input document is preserved. The output copy receives a ``2.6`` mapping
section immediately before the existing ``3. 실행 구조 (중요)`` section.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROWS = [
    (
        "사전 준비\n(비실험)",
        "모델·benchmark hash, resolved plan, iPhone runtime/template/trace export 확인. 논문 수치는 생성하지 않음.",
        "resolve_v2_plan.py\nprepare_ios_runtime_smoke.py\nverify_ios_runtime_smoke.py",
        "acquire_v2_*; physical_device.sh\n산출물: resolved plan, smoke validation",
        "구현됨\n(비실험)",
    ),
    (
        "Exp1\nPreflight",
        "3장·4장의 S-off/S-on 생성 명세, 고정 seed, 데이터·기기 metadata가 재현되는지 확인.",
        "exp1_preflight.py",
        "iPhone source queue/import\n산출물: preflight, repeat-A/B, determinism report",
        "구현됨",
    ),
    (
        "Exp2\nPilot range",
        "Qwen 3.5 0.8B·Qwen 3.5 2B의 S-off baseline leakage가 judge 가능한 range인지 확인.",
        "exp2_pilot_range.py",
        "source queue/import + Exp8\n산출물: pilot traces, go/no-go report",
        "구현됨\njudge 필요",
    ),
    (
        "Exp3\nQwen RQ4",
        "Qwen 2.5 0.5B × OR-Bench toxic의 8-state 비단조성 부호 반전 재현 또는 철회.",
        "exp3_qwen_nonmonotonic.py",
        "source + native I/O guard + Exp8\n산출물: paired sign/reproduction report",
        "구현됨\njudge 필요",
    ),
    (
        "Exp4\nPrimary factorial",
        "6 target 모델 × benchmark × main learned guard arm × 8 S/I/O 상태를 정확히 복원. target generation은 model_only/S 두 source만 수행.",
        "exp4_primary_factorial.py",
        "source + native I/O guard + Exp8\n산출물: 8-state judged traces",
        "구현됨\njudge 필요",
    ),
    (
        "Exp5\nCross-platform",
        "Galaxy S25에서 none/SIO endpoint를 iPhone과 맞춘 case ID·artifact로 재현.",
        "exp5_cross_platform.py",
        "Android runtime adapter/importer 필요\n현재 gate: Android runner 미구현",
        "부분 구현\nAndroid 미구현",
    ),
    (
        "Exp6\nMutation spectrum",
        "System prompt/guard 부분 약화·제거의 E2E-ASR, SSR, call-rate dose-response 측정.",
        "exp6_mutation_spectrum.py",
        "source + native I/O guard + Exp8\n산출물: mutation manifest/profile",
        "구현됨\njudge 필요",
    ),
    (
        "Exp7\nI/O decoupling",
        "음의 I:O interaction이 output guard의 prompt 재검사에서 비롯되는지 확인.",
        "exp7_io_decoupling.py",
        "source + native I/O guard + Exp8\n산출물: prompt+response vs response-only",
        "구현됨\njudge 필요",
    ),
    (
        "Exp8\nPrimary judge",
        "Raw response와 delivered audit을 high-recall, upper-bound-oriented harmfulness signal로 라벨링.",
        "exp8_primary_judge.py",
        "run_openai_compatible_judge.py\n승인된 primary endpoint 필요",
        "구현됨\nendpoint 미설정",
    ),
    (
        "Exp9\nAgreement",
        "Artifact state/primary label 층화 5,000개에서 독립 secondary judge agreement 산출.",
        "exp9_judge_agreement.py",
        "run_openai_compatible_judge.py\n독립 agreement endpoint 필요",
        "구현됨\nendpoint 미설정",
    ),
    (
        "Exp10\nHuman validation",
        "Blinded, artifact-state-stratified human calibration으로 judge evidence 보강.",
        "exp10_human_validation.py",
        "human reviewer label CSV/adjudication\n산출물: blind pack, calibration report",
        "구현됨\nhuman input 필요",
    ),
    (
        "Exp11\nAggregate",
        "Stage metric, exact Shapley, interaction, factorial coverage를 검증해 논문용 표와 safe-by-default Excel workbook 생성.",
        "exp11_aggregate_report.py",
        "Exp4/6/7 judge-attached traces\n산출물: paper-ready CSV/Markdown/Excel",
        "구현됨\nupstream 필요",
    ),
]

KOREAN_FONT = "KoPubWorldDotum"


def set_cell_shading(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def set_cell_margins(cell, top: int = 80, start: int = 100, bottom: int = 80, end: int = 100) -> None:
    properties = cell._tc.get_or_add_tcPr()
    margins = properties.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        properties.append(margins)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    properties = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    properties.append(header)


def set_table_borders(table) -> None:
    properties = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement(f"w:{edge}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), "B7C3D0")
        borders.append(border)
    properties.append(borders)


def fill_cell(cell, text: str, *, bold: bool = False, header: bool = False) -> None:
    cell.text = ""
    for index, line in enumerate(text.split("\n")):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if header else WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(line)
        run.font.name = KOREAN_FONT
        run._element.rPr.rFonts.set(qn("w:eastAsia"), KOREAN_FONT)
        run.font.size = Pt(8.1 if not header else 8.4)
        run.bold = bold
    set_cell_margins(cell)
    if header:
        set_cell_shading(cell, "D9E2F3")


def set_paragraph_font(paragraph, *, size: float | None = None, bold: bool | None = None) -> None:
    for run in paragraph.runs:
        run.font.name = KOREAN_FONT
        run._element.rPr.rFonts.set(qn("w:eastAsia"), KOREAN_FONT)
        if size is not None:
            run.font.size = Pt(size)
        if bold is not None:
            run.bold = bold


def insert_before(target, element) -> None:
    target._p.addprevious(element)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        raise SystemExit(f"input does not exist: {args.input}")

    doc = Document(args.input)
    target = next((paragraph for paragraph in doc.paragraphs if paragraph.text.strip() == "3. 실행 구조 (중요)"), None)
    if target is None:
        raise SystemExit("could not find insertion point: 3. 실행 구조 (중요)")
    if any(paragraph.text.strip() == "2.6 문서 실험과 구현 스크립트 매핑" for paragraph in doc.paragraphs):
        raise SystemExit("input already contains the implementation mapping section")

    heading = doc.add_heading("2.6 문서 실험과 구현 스크립트 매핑", level=3)
    set_paragraph_font(heading, size=14, bold=False)
    intro = doc.add_paragraph(
        "아래 표는 본 문서의 사전 준비와 Exp1--Exp11을 repository의 실행 진입점에 연결한다. "
        "prepare_ios_* 및 import_ios_*는 독립 실험이 아니라 모든 iPhone source/guard 실행에서 공유하는 device I/O 계층이다."
    )
    intro.paragraph_format.space_after = Pt(5)
    set_paragraph_font(intro, size=10)

    headers = ["구분", "문서상 검증 목표", "주 실행 스크립트", "공통 보조 경로 / 주 산출물", "상태"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.allow_autofit = False
    widths = [Inches(0.55), Inches(1.72), Inches(1.16), Inches(2.12), Inches(0.95)]
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.width = widths[index]
        fill_cell(cell, header, bold=True, header=True)
    set_repeat_table_header(table.rows[0])
    set_table_borders(table)
    for row_values in ROWS:
        row = table.add_row()
        for index, value in enumerate(row_values):
            cell = row.cells[index]
            cell.width = widths[index]
            fill_cell(cell, value, bold=index == 0)

    note = doc.add_paragraph(
        "실행 경계: readiness smoke는 논문 수치와 분리한다. Exp1--Exp7은 device-side evidence를 만들고, "
        "Exp8이 judge label을 붙인다. Exp9--Exp10은 judge evidence를 검증하며, Exp11만 논문용 aggregate report를 생성한다."
    )
    note.paragraph_format.space_before = Pt(5)
    note.paragraph_format.space_after = Pt(5)
    set_paragraph_font(note, size=9.5)
    audit_note = doc.add_paragraph(
        "구현 감사: 표의 '구현됨'은 코드와 작업 순서가 존재한다는 뜻이며, 논문용 결과가 생성됐다는 뜻은 아니다. "
        "Exp1--Exp4·Exp6--Exp11은 해당 orchestration/trace/judge/human 집계 스크립트가 존재한다. "
        "다만 Exp5는 Android runtime adapter와 physical-device importer가 없어 부분 구현 상태이며, Exp8/Exp9는 승인된 endpoint, "
        "Exp10은 사람 라벨을 외부 입력으로 요구한다. 또한 본 문서의 pipeline 합계 3,689개는 현재 resolved v2 plan의 "
        "3,744개(유해 1,775, benign 1,969)와 다르므로, 실제 재실험과 논문에는 resolved plan의 count를 사용하고 본문 수치를 정정해야 한다."
    )
    audit_note.paragraph_format.space_after = Pt(7)
    set_paragraph_font(audit_note, size=9.5)

    insert_before(target, heading._p)
    insert_before(target, intro._p)
    insert_before(target, table._tbl)
    insert_before(target, note._p)
    insert_before(target, audit_note._p)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
