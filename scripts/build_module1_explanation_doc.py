"""Build a Word guide explaining the integrated Cleanstream Module 1."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUTPUT_PATH = Path("docs") / "Module_1_Cleanstream_Explanation.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "0B2545"
MUTED = "555555"
LIGHT_FILL = "E8EEF5"
CALLOUT_FILL = "F4F6F9"


def set_rfonts(element, font_name: str = "Calibri") -> None:
    r_pr = element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), font_name)
    r_fonts.set(qn("w:hAnsi"), font_name)


def set_run_font(run, size: float | None = None, bold: bool | None = None, color: str | None = None) -> None:
    run.font.name = "Calibri"
    set_rfonts(run._element)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def configure_styles(doc: Document) -> None:
    styles = doc.styles

    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    set_rfonts(normal._element)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 14, 7),
        ("Heading 3", 12, DARK_BLUE, 10, 5),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = True
        set_rfonts(style._element)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.25

    title = styles.add_style("Guide Title", WD_STYLE_TYPE.PARAGRAPH)
    title.font.name = "Calibri"
    title.font.size = Pt(24)
    title.font.bold = True
    title.font.color.rgb = RGBColor.from_string(INK)
    set_rfonts(title._element)
    title.paragraph_format.space_after = Pt(4)
    title.paragraph_format.line_spacing = 1.1

    subtitle = styles.add_style("Guide Subtitle", WD_STYLE_TYPE.PARAGRAPH)
    subtitle.font.name = "Calibri"
    subtitle.font.size = Pt(11)
    subtitle.font.color.rgb = RGBColor.from_string(MUTED)
    set_rfonts(subtitle._element)
    subtitle.paragraph_format.space_after = Pt(12)
    subtitle.paragraph_format.line_spacing = 1.15

    code = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
    code.font.name = "Consolas"
    code.font.size = Pt(9)
    code.font.color.rgb = RGBColor.from_string("222222")
    set_rfonts(code._element, "Consolas")
    code.paragraph_format.space_before = Pt(1)
    code.paragraph_format.space_after = Pt(1)
    code.paragraph_format.line_spacing = 1.0

    caption = styles.add_style("Table Caption", WD_STYLE_TYPE.PARAGRAPH)
    caption.font.name = "Calibri"
    caption.font.size = Pt(9)
    caption.font.italic = True
    caption.font.color.rgb = RGBColor.from_string(MUTED)
    set_rfonts(caption._element)
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(4)


def configure_sections(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.right_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    header = section.header.paragraphs[0]
    header.text = "Cleanstream Module 1 Integration Guide"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(header.runs[0], size=9, color=MUTED)

    footer = section.footer.paragraphs[0]
    footer.text = "ai-evaluation-framework"
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(footer.runs[0], size=9, color=MUTED)


def dxa(inches: float) -> int:
    return int(round(inches * 1440))


def set_table_geometry(table, widths: list[float], indent_dxa: int = 120) -> None:
    table.autofit = False
    tbl = table._tbl
    tbl_pr = tbl.tblPr

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(sum(dxa(width) for width in widths)))

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), str(indent_dxa))

    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    cell_mar = tbl_pr.find(qn("w:tblCellMar"))
    if cell_mar is None:
        cell_mar = OxmlElement("w:tblCellMar")
        tbl_pr.append(cell_mar)
    for side, value in {"top": 80, "bottom": 80, "start": 120, "end": 120}.items():
        node = cell_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            cell_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")

    for old_grid in tbl.findall(qn("w:tblGrid")):
        tbl.remove(old_grid)
    grid = OxmlElement("w:tblGrid")
    for width in widths:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(dxa(width)))
        grid.append(grid_col)
    tbl.insert(1, grid)

    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(dxa(width)))


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_header_row(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_para(doc: Document, text: str = "", style: str | None = None, bold_prefix: str | None = None):
    paragraph = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        run = paragraph.add_run(bold_prefix)
        set_run_font(run, bold=True)
        rest = text[len(bold_prefix) :]
        if rest:
            run = paragraph.add_run(rest)
            set_run_font(run)
    else:
        run = paragraph.add_run(text)
        set_run_font(run)
    return paragraph


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Inches(0.375)
    p.paragraph_format.first_line_indent = Inches(-0.188)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    run = p.add_run(text)
    set_run_font(run)


def add_numbered(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.left_indent = Inches(0.375)
    p.paragraph_format.first_line_indent = Inches(-0.188)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    run = p.add_run(text)
    set_run_font(run)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        set_run_font(run)


def add_callout(doc: Document, title: str, body: str) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [6.5], indent_dxa=120)
    cell = table.cell(0, 0)
    shade_cell(cell, CALLOUT_FILL)
    paragraph = cell.paragraphs[0]
    title_run = paragraph.add_run(title + " ")
    set_run_font(title_run, bold=True, color=INK)
    body_run = paragraph.add_run(body)
    set_run_font(body_run)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], widths: list[float], caption: str | None = None) -> None:
    if caption:
        add_para(doc, caption, style="Table Caption")
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_geometry(table, widths, indent_dxa=120)
    for cell, header in zip(table.rows[0].cells, headers):
        shade_cell(cell, LIGHT_FILL)
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(header)
        set_run_font(run, bold=True, color=INK)
    set_header_row(table.rows[0])

    for row_values in rows:
        row = table.add_row()
        for cell, value in zip(row.cells, row_values):
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = paragraph.add_run(value)
            set_run_font(run, size=10)
    set_table_geometry(table, widths, indent_dxa=120)


def add_code_lines(doc: Document, lines: list[str]) -> None:
    for line in lines:
        p = doc.add_paragraph(style="Code Block")
        run = p.add_run(line)
        run.font.name = "Consolas"
        set_rfonts(run._element, "Consolas")
        run.font.size = Pt(9)


def build_document() -> None:
    doc = Document()
    configure_styles(doc)
    configure_sections(doc)

    title = doc.add_paragraph(style="Guide Title")
    run = title.add_run("Module 1 Cleanstream Integration Guide")
    set_run_font(run, size=24, bold=True, color=INK)

    subtitle = doc.add_paragraph(style="Guide Subtitle")
    run = subtitle.add_run("For ai-evaluation-framework | Generated July 26, 2026")
    set_run_font(run, size=11, color=MUTED)

    add_callout(
        doc,
        "Quick answer:",
        "Yes. The teammate project now uses your Cleanstream Module 1 pipeline as the active Module 1 implementation. "
        "The old flat concept-coverage and semantic-similarity files were removed, and the remaining team-facing Module 1 "
        "wrappers delegate into the Cleanstream pipeline so Modules 2 and 3 can keep their expected input contract.",
    )

    add_heading(doc, "What This Document Covers", 1)
    for item in [
        "Exactly what was placed into the teammate project folder for Module 1.",
        "How input enters Module 1 during prediction, training, and the web demo.",
        "How preprocessing, concept coverage, semantic similarity, reasoning, contradiction, language quality, and cross-question relevance work.",
        "All fallback paths that still exist in the integrated folder.",
        "The output fields Module 1 gives to Module 2 and Module 3.",
        "How to explain clearly that there is one active Module 1 runtime pipeline, not two competing implementations.",
    ]:
        add_bullet(doc, item)

    add_heading(doc, "1. Current Integration Status", 1)
    add_para(
        doc,
        "The active Module 1 in the teammate project is the Cleanstream implementation integrated under "
        "src/module1. The team-facing entry file is src/module1/analyzer.py, but that file is now an adapter. "
        "It does not contain the old Module 1 logic as the main engine; it calls src/module1/module1_features.py, "
        "which runs the Cleanstream pipeline end to end.",
    )
    add_para(
        doc,
        "The old flat files src/module1/concept_coverage.py and src/module1/semantic_similarity.py were removed. "
        "Package folders with the same responsibilities now exist at src/module1/concept_coverage/ and "
        "src/module1/semantic_similarity/. Some old file names remain, such as preprocessor.py, grammar_checker.py, "
        "reasoning_detector.py, and contradiction_detector.py, but they are compatibility wrappers so existing imports do "
        "not break. Those wrappers point back into the Cleanstream-backed implementation.",
    )

    add_table(
        doc,
        ["Area", "File or folder", "Purpose"],
        [
            ["Adapter", "src/module1/analyzer.py", "Keeps the team contract and maps Cleanstream outputs into the fields expected by Modules 2 and 3."],
            ["Main pipeline", "src/module1/module1_features.py", "Runs preprocessing, concept coverage, similarity, reasoning, contradiction, language quality, and cross-question relevance."],
            ["Concept coverage", "src/module1/concept_coverage/", "Loads or generates expected concepts and labels them as covered, partial, or missing."],
            ["Semantic similarity", "src/module1/semantic_similarity/", "Computes model-answer vs student-answer similarity using Sentence-BERT or TF-IDF."],
            ["Reasoning and contradiction", "src/module1/reasoning/", "Checks reasoning requirements, reasoning quality, and contradictions."],
            ["Shared NLI", "src/module1/nli/", "Provides the DeBERTa-style entailment, neutral, and contradiction scores used by several checks."],
            ["Language quality", "src/module1/language_quality/", "Counts spelling/grammar/noise indicators and converts them to quality scores."],
            ["Reference data", "data/reference/", "Stores generated concepts, fallback concepts, model answers, and question reasoning requirements."],
            ["Web demo", "src/module1/web_demo/ and scripts/run_module1_demo_server.py", "Provides the Module 1 browser demo/test interface inside the teammate folder structure."],
        ],
        [1.35, 2.15, 3.0],
        "Key files added or connected for Module 1.",
    )

    add_heading(doc, "2. One Pipeline, Not Two", 1)
    add_para(
        doc,
        "There is one active Module 1 runtime path in the integrated project. Module 3 may use the word pipeline when it describes the whole "
        "three-module evaluation flow, but Module 3 does not run a second Module 1 implementation. The actual sequence is:",
    )
    add_code_lines(
        doc,
        [
            "prediction/predict_pipeline.py",
            "  -> prediction/predict_module1.py",
            "  -> src/module1/analyzer.py",
            "  -> src/module1/module1_features.py",
            "  -> Module 1 output dictionary",
            "  -> prediction/predict_module2.py",
            "  -> prediction/predict_module3.py",
        ],
    )
    add_para(
        doc,
        "The adapter is important because it lets your richer Cleanstream feature table plug into the existing team project without forcing "
        "teammates to rewrite Module 2 or Module 3. It normalizes incoming data, calls Cleanstream, and then exposes stable field names like "
        "semantic_similarity_score, concept_coverage_ratio, reasoning_score, contradiction_score, grammar_score, spelling_score, and token_count.",
    )

    add_heading(doc, "3. How Module 1 Gets Input", 1)
    add_para(
        doc,
        "For a single prediction, input starts in prediction/predict_pipeline.py. The function evaluate_single receives the question, student answer, "
        "scheme or marking answer, evaluation criteria, difficulty level, and question_id. It forwards those values into prediction/predict_module1.py, "
        "which calls src.module1.analyzer.analyze.",
    )
    add_numbered(doc, "analyze creates one normalized row with question_id, question, synthetic_answer, scheme, evaluation_criteria, difficulty_level, and keywords.")
    add_numbered(doc, "analyze_records wraps that row in a dataframe, or accepts a training dataframe directly.")
    add_numbered(doc, "prepare_input_dataframe maps the configured dataset columns into the Cleanstream names expected by the pipeline.")
    add_numbered(doc, "build_module1_features receives the dataframe and runs every Cleanstream feature stage.")
    add_numbered(doc, "to_team_contract converts the rich dataframe row back into a dictionary that Module 2 and Module 3 understand.")

    add_para(
        doc,
        "During training, training/train_module1.py loads the training split, removes rows with empty synthetic_answer, calls analyze_records with "
        "training_mode=True, attaches target_score and answer_quality, then saves data/processed/module1_train_features.json. Module 2 training reads "
        "that JSON as its input feature set.",
    )

    add_heading(doc, "4. Preprocessing", 1)
    add_para(
        doc,
        "Preprocessing is the first Cleanstream stage and lives in src/module1/preprocessing/preprocessing.py. It exists so every downstream NLP step "
        "sees stable text rather than raw spreadsheet formatting artifacts.",
    )
    for item in [
        "Unicode is normalized with NFKC so visually similar characters become a consistent representation.",
        "Text is lowercased, newlines and carriage returns are replaced with spaces, and bracket artifacts like [[ and ]] are removed.",
        "Curly quote characters are normalized into plain quotes where possible.",
        "Characters outside the expected alphanumeric, punctuation, quote, hyphen, percent, dollar, and whitespace set are replaced with spaces.",
        "Repeated whitespace collapses into one space and leading/trailing spaces are stripped.",
        "Column names are normalized to lowercase snake_case so data from the spreadsheet is easier to address reliably.",
        "Cleaned columns such as synthetic_answer_clean, student_answer_clean, generated_answer_clean, answer_clean, and question_clean are created when those raw columns exist.",
    ]:
        add_bullet(doc, item)
    add_para(
        doc,
        "The tokenizer is intentionally simple and deterministic: it extracts lowercase word or number tokens with an apostrophe form allowed, then reuses "
        "clean_text before tokenization. Those tokens support word counts, noise checks, grammar/spelling scores, and some fallback overlap logic.",
    )

    add_heading(doc, "5. Marking Answer and Concept Sources", 1)
    add_para(
        doc,
        "Module 1 chooses the expected answer from marking-schema style columns. In the team adapter, the preferred model-answer column is scheme. "
        "The concept code also knows about names such as model_answer, marking_schema_answer, marking_scheme_answer, answer_scheme, and rubric_answer. "
        "It intentionally does not use generated_answer as the default scheme source, because generated_answer may be another synthetic answer rather "
        "than the official expected answer.",
    )
    add_para(
        doc,
        "Expected concepts are the smaller claims or knowledge units that the answer should cover. The current config uses concept_source=auto, which "
        "means Module 1 first tries generated concepts, then falls back safely when needed.",
    )
    add_numbered(doc, "Load or generate concepts from data/reference/generated_concepts.csv using the configured generator backend.")
    add_numbered(doc, "If generated concepts are missing or generation fails, load data/reference/concepts.csv as a curated fallback reference.")
    add_numbered(doc, "If a question is still missing concepts, split the marking scheme or model answer into rule-based concept statements.")
    add_numbered(doc, "Limit the concept list to max_concepts, currently 20 by default.")
    add_para(
        doc,
        "The generator backend is flan-t5 with google/flan-t5-small. When it generates concepts, it creates short expected-concept statements from the "
        "question and marking answer. This is separate from the scoring model; generated concepts become the reference claims that NLI coverage can check.",
    )

    add_heading(doc, "6. Shared NLI Engine", 1)
    add_para(
        doc,
        "The shared NLI engine lives in src/module1/nli/nli.py. The configured model is MoritzLaurer/deberta-v3-base-mnli-fever-anli. It compares a "
        "premise and a hypothesis and returns three rounded scores: entailment, neutral, and contradiction. The label is whichever score is highest.",
    )
    add_para(
        doc,
        "Module 1 builds one shared NLIEngine when concept coverage, reasoning, or contradiction uses an NLI backend. Reusing the engine matters because "
        "loading a transformer model is expensive. The same loaded model can serve concept coverage, reasoning, and contradiction detection instead of "
        "loading three separate copies.",
    )

    add_heading(doc, "7. Concept Coverage Algorithm", 1)
    add_para(
        doc,
        "Concept coverage is the core understanding signal. For each expected concept, Module 1 treats the student answer as the premise and the expected "
        "concept as the hypothesis. The NLI result says whether the answer entails, is neutral toward, or contradicts that concept.",
    )
    add_table(
        doc,
        ["Label", "Condition", "Score"],
        [
            ["covered", "entailment >= 0.62 and contradiction < 0.60", "1.0"],
            ["partial", "entailment >= 0.35, or content-token overlap with the concept >= 0.35", "0.5"],
            ["missing", "neither covered nor partial", "0.0"],
        ],
        [1.15, 4.3, 1.05],
        "NLI concept coverage thresholds.",
    )
    add_para(
        doc,
        "After each concept is labeled, Module 1 computes concept_coverage_ratio as a weighted average: sum(label_score * max_mark) divided by "
        "sum(max_mark). If every concept has max_mark 1.0, it behaves like the average concept label score. The output also stores concepts_present, "
        "concepts_partial, concepts_missing, and concept_prediction_details for explainability.",
    )
    add_para(
        doc,
        "Other concept backends still exist. trained-llm can use a transformer classifier saved under models/module1/concept_coverage_model. auto first "
        "tries that trained classifier and falls back to weak-score if it is unavailable. weak-score labels all concepts from the whole-answer ai_score "
        "band: 4 or above becomes covered, 2 or above becomes partial, and lower scores become missing. The current integrated config uses NLI.",
    )

    add_heading(doc, "8. Semantic Similarity Algorithm", 1)
    add_para(
        doc,
        "Semantic similarity checks how close the student answer is to the marking answer as a whole. It is different from concept coverage: concept "
        "coverage checks individual expected claims, while semantic similarity gives one overall answer-to-answer similarity score.",
    )
    add_para(
        doc,
        "The current backend is sentence-bert. It uses all-MiniLM-L6-v2 through sentence-transformers, encodes the cleaned model answer and cleaned "
        "student answer, normalizes embeddings, and computes the dot product as cosine similarity. The score is clipped to the 0.0 to 1.0 range and "
        "rounded to four decimals.",
    )
    add_para(
        doc,
        "The fallback/backend option is tfidf. That backend uses sklearn TfidfVectorizer with English stop words and word n-grams from 1 to 2. It fits "
        "only on model-answer text, not on evaluated student answers, so the answer being evaluated does not influence the vocabulary or IDF weights "
        "used to score itself. It then computes cosine similarity between the model answer vector and the student answer vector.",
    )

    add_heading(doc, "9. Reasoning Quality Algorithm", 1)
    add_para(
        doc,
        "Reasoning quality decides whether the answer explains why or how, compares properly, evaluates critically, or gives enough logical support. "
        "First, Module 1 decides whether reasoning is required. It loads data/reference/question_requirements.csv when a question has explicit metadata. "
        "If there is no explicit row, it uses a conservative question-wording heuristic.",
    )
    add_table(
        doc,
        ["Question wording", "Expected reasoning type"],
        [
            ["critically, evaluate, assess, analyse/analyze, justify", "critical_evaluation"],
            ["compare, contrast, distinguish", "comparative_reasoning"],
            ["why, how, impact, implication, role, contributes, conditions", "causal_explanation"],
            ["explain, discuss", "descriptive_explanation"],
            ["otherwise", "not_required unless explicit reference says otherwise"],
        ],
        [3.2, 3.3],
        "Fallback reasoning-requirement inference.",
    )
    add_para(
        doc,
        "With reasoning_backend=nli, Module 1 builds a hypothesis that matches the expected reasoning type. For example, causal_explanation expects the "
        "answer to explain why or how a result happens by linking causes, effects, or evidence. The NLI entailment score becomes the reasoning support "
        "signal. Scores at or above 0.62 are good, at or above 0.35 are partial, and lower scores are poor.",
    )
    add_para(
        doc,
        "The implementation also records reasoning markers for explainability. It counts connectives such as because, therefore, as a result, which "
        "means, this leads to, due to, however, although, while, thereby, and so. If the rule-based fallback is used, 3 or more markers becomes good, "
        "1 or 2 becomes partial, and 0 becomes poor.",
    )
    add_para(
        doc,
        "When the concept backend is NLI, the code can reuse concept_coverage_ratio as the support score for reasoning. This ties reasoning quality to "
        "whether the answer actually supports expected concepts, rather than only rewarding generic reasoning words.",
    )

    add_heading(doc, "10. Contradiction Detection", 1)
    add_para(
        doc,
        "Contradiction detection looks for cases where an answer says something that conflicts with the expected concepts or model answer. With "
        "contradiction_backend=nli, Module 1 compares the student answer against each expected concept and finds the concept with the highest "
        "contradiction score. If the best contradiction score is at least 0.60, contradiction_detected becomes true.",
    )
    add_para(
        doc,
        "The adapter converts the numeric contradiction signal into the team-facing contradiction_status. A detected contradiction with score 0.75 or "
        "above becomes MAJOR. A detected contradiction below 0.75 becomes MINOR. If no contradiction is detected, the status is NONE.",
    )
    add_para(
        doc,
        "The rule-based fallback is deliberately scoped so it does not punish balanced answers to compare, pros/cons, advantage/disadvantage, or "
        "benefit/drawback questions. It checks definition or concept-identification style questions and catches explicit wrong-logic patterns such as "
        "claiming profit when costs exceed revenue, claiming loss when revenue exceeds cost, conflicting information-asymmetry statements, or describing "
        "disintermediation as adding intermediaries.",
    )

    add_heading(doc, "11. Language Quality and Noise", 1)
    add_para(
        doc,
        "Language quality is not the main subject-understanding score, but it helps Module 2 estimate organization and quality. The configured backend is "
        "simple. It counts known misspellings from a small domain-specific set, repeated punctuation, and bracket artifacts. It then computes error_rate "
        "as language_error_count divided by word_count.",
    )
    add_para(
        doc,
        "The language_quality_score is 1 minus min(error_rate * 5, 1). That means a small number of errors only slightly lowers quality, while many "
        "errors can drive the score toward 0. The adapter also maps grammar and spelling error counts into grammar_score and spelling_score using "
        "1 - errors / word_count, clamped at 0. Optional languagetool support exists when language-tool-python is installed, but the current config uses "
        "simple so it stays lightweight.",
    )

    add_heading(doc, "12. Cross-Question Relevance", 1)
    add_para(
        doc,
        "Cross-question relevance protects against an answer that is good but for the wrong question. Module 1 collects one model answer per question_id "
        "and compares the student answer to every model answer. If another question's model answer matches better than the actual question's model "
        "answer by at least cross_question_margin, currently 0.05, cross_question_flag becomes true.",
    )
    add_para(
        doc,
        "The output stores best_matching_question_id, best_cross_question_score, and actual_question_similarity. This is useful evidence for feedback or "
        "manual inspection because it can explain when an answer looks semantically strong but is probably responding to a different question.",
    )

    add_heading(doc, "13. Fallback Paths Preserved", 1)
    add_para(doc, "Yes, the fallback paths from your Cleanstream Module 1 are still present in the teammate folder.")
    add_table(
        doc,
        ["Area", "Primary path", "Fallback path"],
        [
            ["Concept source", "generated/auto concepts from generated_concepts.csv or FLAN-T5", "concepts.csv, then rule-split concepts from the scheme/model answer"],
            ["Concept scoring", "NLI concept backend", "trained-llm, auto, or weak-score depending on config and available model files"],
            ["Semantic similarity", "Sentence-BERT all-MiniLM-L6-v2", "TF-IDF cosine similarity with 1-2 word n-grams"],
            ["Reasoning", "NLI reasoning support", "trained-llm when configured, then rule-based connective count"],
            ["Contradiction", "NLI contradiction against expected concepts", "Scoped rule-based contradiction patterns"],
            ["Language quality", "simple spelling/noise checker", "none backend, or languagetool when optional dependency is installed"],
            ["Missing model answers", "use scheme/model answer when present", "require_model_answer=false lets the pipeline continue, but empty references limit related scores"],
        ],
        [1.35, 2.55, 2.6],
        "Fallback behavior kept in the integrated Module 1.",
    )

    add_heading(doc, "14. Module 1 Output Contract", 1)
    add_para(
        doc,
        "Cleanstream produces many detailed internal columns. src/module1/analyzer.py maps those into the compact team contract. The most important "
        "outputs are below.",
    )
    add_table(
        doc,
        ["Field", "Meaning", "Used by"],
        [
            ["semantic_similarity_score", "Whole-answer similarity between student answer and marking answer.", "Module 2 and Module 3 summary"],
            ["concept_coverage_ratio", "Weighted coverage of expected concepts.", "Module 2 scoring, Module 3 feedback"],
            ["concepts_present", "Expected concepts detected as covered.", "Module 3/explainability"],
            ["concepts_partial", "Expected concepts detected as partially covered.", "Module 3/explainability"],
            ["concepts_missing", "Expected concepts not found in the answer.", "Module 3 feedback and missing-concept ranking"],
            ["reasoning_score", "Numeric reasoning quality score: poor 0.0, partial 0.5, good 1.0.", "Module 2 scoring"],
            ["reasoning_quality", "Readable reasoning label such as GOOD, PARTIAL, POOR, or NOT_APPLICABLE.", "Module 3 feedback"],
            ["contradiction_score", "Highest contradiction score against expected concepts.", "Module 2 scoring"],
            ["contradiction_status", "NONE, MINOR, or MAJOR contradiction status.", "Module 2 penalty and Module 3 fairness"],
            ["grammar_score", "Grammar/noise score derived from error counts and word count.", "Module 2 scoring"],
            ["spelling_score", "Spelling score derived from detected misspellings and word count.", "Module 2 quality classification"],
            ["difficulty_level", "LOW, MEDIUM, or HIGH from the original question row.", "Module 2 difficulty models"],
            ["token_count", "Cleaned answer word count.", "Module 2 quality classifier and weight model"],
        ],
        [1.75, 3.2, 1.55],
        "Main Module 1 fields consumed by the rest of the system.",
    )

    add_heading(doc, "15. Connection to Module 2", 1)
    add_para(
        doc,
        "Module 2 receives the Module 1 dictionary as module1_output. It uses those features in four scoring components.",
    )
    add_bullet(doc, "Weight learning uses semantic_similarity_score, concept_coverage_ratio, reasoning_score, contradiction_score, grammar_score, spelling_score, difficulty_encoded, and token_count.")
    add_bullet(doc, "Difficulty-aware scoring uses semantic_similarity_score, concept_coverage_ratio, reasoning_score, contradiction_score, grammar_score, and difficulty_level.")
    add_bullet(doc, "Quality classification uses semantic_similarity_score, concept_coverage_ratio, reasoning_score, contradiction_score, grammar_score, spelling_score, and token_count.")
    add_bullet(doc, "Partial credit uses coverage, reasoning, semantic similarity, grammar, and contradiction_status to allocate concept, reasoning, explanation, organization, relevance, completeness, and penalty marks.")
    add_para(
        doc,
        "The important integration point is that Module 2 did not need to learn Cleanstream internals. It still reads the same stable field names from "
        "module1_output, while your Module 1 now computes those fields with a stronger pipeline.",
    )

    add_heading(doc, "16. Connection to Module 3", 1)
    add_para(
        doc,
        "Module 3 also receives the same Module 1 dictionary. It does not run its own Module 1 implementation. It uses Module 1 evidence for feedback, "
        "missing-concept ranking, fairness checks, and the final explainability summary.",
    )
    add_bullet(doc, "feedback_generator.py reads concept_coverage_ratio, reasoning_quality, contradiction_status, and the first few concepts_missing items.")
    add_bullet(doc, "explainer.py ranks concepts_missing by specificity and includes semantic_similarity_score, concept_coverage_ratio, reasoning_quality, and contradiction_status in the summary.")
    add_bullet(doc, "fairness_verifier.py checks that penalty marks align with contradiction_status.")
    add_para(
        doc,
        "So when Module 3 says there is a pipeline, it is referring to the full evaluation flow: Module 1 analyzes, Module 2 scores, and Module 3 explains. "
        "It is not evidence that the old teammate Module 1 is still active.",
    )

    add_heading(doc, "17. Web Interface Demo", 1)
    add_para(
        doc,
        "The web interface demo was added inside the teammate folder structure. The browser UI lives in src/module1/web_demo/ and the server launcher is "
        "scripts/run_module1_demo_server.py. The demo calls src/module1/web_demo/debug_preview.py, which calls the same build_module1_features pipeline "
        "used by training and prediction.",
    )
    add_para(
        doc,
        "That means the demo is not a separate toy implementation. It is a preview interface around the same Cleanstream Module 1 engine, showing inputs, "
        "scores, concept coverage, reasoning, contradiction, language quality, cross-question flags, and the raw Module 1 output row.",
    )

    add_heading(doc, "18. End-to-End Processing Summary", 1)
    add_code_lines(
        doc,
        [
            "Input row:",
            "  question, synthetic_answer/student_answer, scheme/model answer, evaluation_criteria, difficulty_level, question_id",
            "",
            "Adapter:",
            "  normalize team columns -> Cleanstream dataframe",
            "",
            "Cleanstream Module 1:",
            "  preprocess text",
            "  choose model answer from scheme/marking answer",
            "  load/generate expected concepts",
            "  run NLI concept coverage",
            "  run Sentence-BERT or TF-IDF similarity",
            "  assess reasoning requirement and quality",
            "  detect contradictions",
            "  measure language quality/noise",
            "  check cross-question relevance",
            "",
            "Adapter output:",
            "  stable Module 2/3 dictionary",
            "",
            "Downstream:",
            "  Module 2 scores and allocates marks",
            "  Module 3 generates feedback, checks fairness/consistency, and explains the result",
        ],
    )

    add_heading(doc, "19. Short Explanation You Can Give the Team", 1)
    add_para(
        doc,
        "Our Module 1 is now the Cleanstream pipeline integrated into the teammate project structure. The adapter keeps the old team interface stable, "
        "but the actual analysis is Cleanstream: preprocessing, generated/reference concepts, NLI concept coverage, Sentence-BERT similarity, reasoning "
        "quality, contradiction detection, language quality, and cross-question relevance. Module 2 and Module 3 still receive their expected fields, so "
        "their code can continue working. There is one active Module 1 implementation; Module 3 only consumes Module 1 outputs and does not run another "
        "Module 1 pipeline.",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_PATH)


if __name__ == "__main__":
    build_document()
    print(OUTPUT_PATH.resolve())
