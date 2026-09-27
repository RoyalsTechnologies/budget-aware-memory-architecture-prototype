import os
import sys


def main():
    # Ensure python-pptx is installed
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN
        from pptx.enum.shapes import MSO_SHAPE
    except ImportError:
        print("python-pptx is not installed. Installing it now...")
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "python-pptx"])
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN
        from pptx.enum.shapes import MSO_SHAPE

    print("Generating PPTX presentation with Professor Speaker Scripts...")
    prs = Presentation()

    # Set to 16:9 widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Branding Colors
    UG_NAVY = RGBColor(0, 28, 72)  # #001C48 - Deep Navy Blue
    UG_GOLD = RGBColor(197, 160, 89)  # #C5A059 - University of Ghana Gold
    CHARCOAL = RGBColor(33, 37, 41)  # #212529 - Dark text
    WHITE = RGBColor(255, 255, 255)

    # Logo Paths
    logo_ug_path = "docs/poster/logo_ug.png"
    logo_dcs_path = "docs/poster/logo_dcs_prc.png"

    # Helpers
    def set_font(
        run, name="Calibri", size_pt=14, bold=False, italic=False, color=CHARCOAL
    ):
        run.font.name = name
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color

    def add_top_bar(slide, title_text):
        # Header background block (Navy)
        header_shape = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.1)
        )
        header_shape.fill.solid()
        header_shape.fill.fore_color.rgb = UG_NAVY
        header_shape.line.color.rgb = UG_NAVY

        # Gold accent line below header
        accent_shape = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.1), Inches(13.333), Inches(0.08)
        )
        accent_shape.fill.solid()
        accent_shape.fill.fore_color.rgb = UG_GOLD
        accent_shape.line.color.rgb = UG_GOLD

        # Slide Title text
        txBox = slide.shapes.add_textbox(
            Inches(0.5), Inches(0.15), Inches(10), Inches(0.8)
        )
        tf = txBox.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        run = p.add_run()
        run.text = title_text
        set_font(run, name="Arial", size_pt=28, bold=True, color=WHITE)

        # Subtle logo in top right if available
        if os.path.exists(logo_ug_path):
            slide.shapes.add_picture(
                logo_ug_path, Inches(12.2), Inches(0.15), width=Inches(0.8)
            )

    def add_notes(slide, notes_text):
        notes_slide = slide.notes_slide
        text_frame = notes_slide.notes_text_frame
        text_frame.text = notes_text

    blank_layout = prs.slide_layouts[6]

    # ==========================================
    # SLIDE 1: Title Slide (Custom Widescreen)
    # ==========================================
    slide1 = prs.slides.add_slide(blank_layout)

    # Dark Navy Background
    bg = slide1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5)
    )
    bg.fill.solid()
    bg.fill.fore_color.rgb = UG_NAVY
    bg.line.fill.background()

    # Gold Accent Stripe (Left)
    stripe = slide1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.4), Inches(7.5)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = UG_GOLD
    stripe.line.fill.background()

    # Title & Subtitle box
    txBox = slide1.shapes.add_textbox(
        Inches(1.0), Inches(1.6), Inches(11.333), Inches(3.0)
    )
    tf = txBox.text_frame
    tf.word_wrap = True

    p_title = tf.paragraphs[0]
    r_title = p_title.add_run()
    r_title.text = "Budget-Aware Memory Architectures\nfor Long-Horizon Agentic Systems"
    set_font(r_title, name="Arial", size_pt=38, bold=True, color=WHITE)
    p_title.space_after = Pt(20)

    p_sub = tf.add_paragraph()
    r_sub = p_sub.add_run()
    r_sub.text = "MSc Computer Science Thesis Defense"
    set_font(r_sub, name="Calibri", size_pt=20, bold=False, italic=True, color=UG_GOLD)

    # Details Box (Bottom Left)
    detBox = slide1.shapes.add_textbox(
        Inches(1.0), Inches(4.8), Inches(7.5), Inches(2.0)
    )
    dtf = detBox.text_frame
    dtf.word_wrap = True

    lines = [
        ("Candidate:", " Alexander Adade"),
        ("Supervisor:", " Prof. Isaac Wiafe"),
        ("Institution:", " Dept. of Computer Science, University of Ghana"),
    ]
    for i, (label, val) in enumerate(lines):
        p = dtf.paragraphs[0] if i == 0 else dtf.add_paragraph()
        r1 = p.add_run()
        r1.text = label
        set_font(r1, name="Calibri", size_pt=14, bold=True, color=UG_GOLD)
        r2 = p.add_run()
        r2.text = val
        set_font(r2, name="Calibri", size_pt=14, color=WHITE)

    # Add Logos (Bottom Right)
    if os.path.exists(logo_ug_path):
        slide1.shapes.add_picture(
            logo_ug_path, Inches(10.2), Inches(4.8), width=Inches(1.1)
        )
    if os.path.exists(logo_dcs_path):
        slide1.shapes.add_picture(
            logo_dcs_path, Inches(11.6), Inches(4.8), width=Inches(1.1)
        )

    # Add Speaker Script for Slide 1
    add_notes(
        slide1,
        "SPEAKER NOTES:\n\n"
        "Distinguished members of the committee. This is a systems thesis. I treat agent memory as a budgeted control problem. "
        "The primary experiment is a live MetaTrader 5 forex agent. I compare BA-HAM with Budgeted Retrieval, HiAgent, and APC "
        "on the same analysis-and-demo-trade task. Quality is matched; I report token cost. I do not claim a new memory theory, "
        "and I do not claim trading profit. Under the supervision of Prof. Isaac Wiafe, we built BA-HAM: five memory tiers and "
        "a dual budget-aware controller. I will go in this order: problem and gap, research questions, the artifact, "
        "the method, then the live step50_live evaluation.",
    )

    # ==========================================
    # SLIDE 2: Introduction & Motivation
    # ==========================================
    slide2 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide2, "1. Introduction & Motivation")

    # Column 1 (Left)
    col1 = slide2.shapes.add_textbox(
        Inches(0.75), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "The Rise of LLM Agents"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "Autonomous LLM agents solve complex tasks by executing tool-use loops iteratively.",
        "Horizon scale has expanded from single-turn QA to massive, multi-step execution flows.",
        "Examples include repository-wide software coding, continuous database tuning, and real-time financial market analysis.",
    ]
    for b in bullets:
        p = tf1.add_paragraph()
        p.level = 0
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Column 2 (Right)
    col2 = slide2.shapes.add_textbox(
        Inches(6.98), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True

    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "The Memory Bottleneck"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "Unrestricted context accumulation causes context window exhaustion and high inference costs.",
        "Cognitive overload triggers 'Lost in the Middle' retrieval failures.",
        "Crucial Research Goal: We must treat memory management under explicit token budgets as a first-class control problem.",
    ]
    for b in bullets:
        p = tf2.add_paragraph()
        p.level = 0
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Add Speaker Script for Slide 2
    add_notes(
        slide2,
        "SPEAKER NOTES:\n\n"
        "Let us begin with the core motivation behind this work. We are witnessing a rapid rise in autonomous LLM agents "
        "capable of executing complex tool-use loops. However, as the task horizon scales from simple single-turn QA "
        "to massive, multi-step execution flows—such as repository-wide debugging, continuous database tuning, or real-time "
        "financial market analysis—agents hit a major memory bottleneck. Unrestricted context accumulation causes severe "
        "context window exhaustion, high API pricing, and retrieval degradation such as the 'lost-in-the-middle' phenomenon. "
        "Therefore, our crucial research goal is to treat memory management under explicit token budgets as a first-class "
        "control problem, rather than relying on passive retrieval or heuristic compression.",
    )

    # ==========================================
    # SLIDE 3: Problem Statement
    # ==========================================
    slide_ps = prs.slides.add_slide(blank_layout)
    add_top_bar(slide_ps, "2. Problem Statement")

    col1 = slide_ps.shapes.add_textbox(
        Inches(0.75), Inches(1.5), Inches(11.833), Inches(1.2)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = (
        "Long-horizon LLM agents must remember early facts across many steps, "
        "but carrying the full history in context every step is expensive and noisy."
    )
    set_font(r, size_pt=18, italic=True, color=UG_NAVY)

    col2 = slide_ps.shapes.add_textbox(
        Inches(0.75), Inches(2.8), Inches(5.8), Inches(3.8)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "Why current systems fail"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)
    failures = [
        ("Budgeted Retrieval:", " stays cheap, but has no hierarchy or controller."),
        (
            "HiAgent:",
            " organizes working memory by subgoals, but is budget-blind, so token cost grows.",
        ),
        ("APC:", " reuses plans cheaply, but is fact-blind, so delayed recall fails."),
    ]
    for label, desc in failures:
        p = tf2.add_paragraph()
        p.space_after = Pt(10)
        r1 = p.add_run()
        r1.text = "• " + label
        set_font(r1, size_pt=16, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = desc
        set_font(r2, size_pt=16)

    col3 = slide_ps.shapes.add_textbox(
        Inches(6.9), Inches(2.8), Inches(5.7), Inches(3.8)
    )
    tf3 = col3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    r = p.add_run()
    r.text = "The core gap"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)
    gaps = [
        "Memory is organized, but not controlled under an explicit token budget.",
        "Quality, low cost, and robustness cannot be maximized together without a budget-aware controller.",
        "The problem is not that agents have no memory. The problem is deciding what should enter the context window.",
    ]
    for g in gaps:
        p = tf3.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + g
        set_font(r, size_pt=16)

    add_notes(
        slide_ps,
        "SPEAKER NOTES:\n\n"
        "The problem is straightforward. Long-horizon agents must remember early facts, but putting the full history "
        "into the prompt every step is expensive and noisy. Existing systems fail in different ways. Budgeted Retrieval "
        "can stay cheap, but it has no hierarchical memory or controller. HiAgent organizes working memory around "
        "subgoals, but it is budget-blind, so token cost grows. APC reuses plans cheaply, but it is fact-blind, so "
        "delayed recall fails. The core gap is that memory is organized, but not controlled under an explicit token budget. "
        "The problem is not that agents have no memory. The problem is that they do not decide, under a budget, "
        "what should enter the context window.",
    )

    # ==========================================
    # SLIDE 4: The Memory Management Trilemma
    # ==========================================
    slide3 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide3, "3. The Memory Management Trilemma")

    # Column 1 (Left) - Trilemma Definition
    col1 = slide3.shapes.add_textbox(
        Inches(0.75), Inches(1.6), Inches(6.0), Inches(5.0)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "The Three Conflicting Demands"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    demands = [
        (
            "Task Quality (Success):",
            " Maximizing reasoning, recall, and plan consistency across long steps.",
        ),
        (
            "Token Efficiency (Cost):",
            " Restricting context length to bound pricing, latency, and window limits.",
        ),
        (
            "Robustness (Safety):",
            " Gating context to avoid stale facts, semantic drift, or poisoned memory inputs.",
        ),
    ]
    for label, desc in demands:
        p = tf1.add_paragraph()
        p.space_after = Pt(10)
        r1 = p.add_run()
        r1.text = "• " + label
        set_font(r1, size_pt=16, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = desc
        set_font(r2, size_pt=15)

    # Column 2 (Right) - SOTA Gap
    col2 = slide3.shapes.add_textbox(
        Inches(7.38), Inches(1.6), Inches(5.2), Inches(5.0)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True

    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "Why Current Systems Fail"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    gaps = [
        "Budget-Blindness: Hierarchical working memories (e.g. HiAgent) ignore token thresholds, leading to massive context inflation.",
        "Factual-Blindness: Procedural caches (e.g. APC) adapt templates cleanly but cannot recall early-step episodic facts.",
        "No Active Governance: Pure RAG is passive and highly vulnerable to poisoned distractors or stale data drift.",
    ]
    for g in gaps:
        p = tf2.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + g
        set_font(r, size_pt=15)

    # Add Speaker Script for Slide 3
    add_notes(
        slide3,
        "SPEAKER NOTES:\n\n"
        "We formalize these challenges as the 'Memory Management Trilemma'. An agent's memory system must simultaneously "
        "satisfy three conflicting demands: Task Quality, which maximizes success; Token Efficiency, which bounds inference cost "
        "and latency; and Robustness, which gates context to prevent stale or poisoned memory from corrupting execution. "
        "Existing SOTA systems fail because they are either budget-blind—like HiAgent, which structures memory around subgoals "
        "but suffers from linear context inflation—or factually-blind—like Agentic Plan Caching (APC), which caches procedural "
        "templates but completely collapses on tasks requiring factual delayed recall. Passive, pure RAG retrieval is "
        "unstructured and lacks active governance. BA-HAM is designed to resolve this trilemma by actively gating and routing "
        "memories according to a multi-objective utility function.",
    )

    # ==========================================
    # SLIDE 5: Research Questions
    # ==========================================
    slide4 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide4, "4. Central Research Questions")

    txBox = slide4.shapes.add_textbox(
        Inches(0.75), Inches(1.6), Inches(11.833), Inches(5.0)
    )
    tf = txBox.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.space_after = Pt(14)
    r = p.add_run()
    r.text = "Formulating the Systems Investigation"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)

    rqs = [
        (
            "RQ1 (Control):",
            " On a live MT5 forex agent, using the same MemoryController seam, does BA-HAM improve the success–recall–token trade-off vs Budgeted Retrieval, HiAgent, and APC?",
        ),
        (
            "RQ2 (Mechanism):",
            " Which parts matter: controller, fact index, plan-cache, archive? Supporting store-level ablation, with numbers.",
        ),
        (
            "RQ3 (Learnability):",
            " On held-out delayed-recall store tasks, does baham match baham_utility on success, recall, and tokens without breaking hard constraints?",
        ),
    ]
    for label, body in rqs:
        p = tf.add_paragraph()
        p.space_after = Pt(12)
        r1 = p.add_run()
        r1.text = "• " + label
        set_font(r1, size_pt=16, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = body
        set_font(r2, size_pt=16)

    # Add Speaker Script for Slide 4
    add_notes(
        slide4,
        "SPEAKER NOTES:\n\n"
        "Three questions. RQ1 is step50_live: same forex task, four memory systems, same MemoryController seam, report tokens at matched quality. "
        "RQ2 is the supporting store ablation, with numbers. RQ3 is baham versus baham_utility on the held-out delayed-recall store protocol. "
        "Quality matches at 1.00; tokens are 19.4 versus 21.8; the policy fires on the final recall step and falls back mid-horizon.",
    )

    # ==========================================
    # SLIDE 6: Research Objectives (map to RQs)
    # ==========================================
    slide_obj = prs.slides.add_slide(blank_layout)
    add_top_bar(slide_obj, "5. Research Objectives")

    txBox = slide_obj.shapes.add_textbox(
        Inches(0.75), Inches(1.5), Inches(11.833), Inches(5.3)
    )
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Aim: Design and evaluate a budget-aware hierarchical memory architecture so long-horizon agents keep quality while using fewer tokens."
    set_font(r, size_pt=17, italic=True, color=UG_NAVY)
    p.space_after = Pt(18)

    objectives = [
        (
            "1. Build BA-HAM:",
            " five memory tiers plus a budget-aware controller (utility teacher and learned REINFORCE policy).",
        ),
        (
            "2. Compare fairly:",
            " same live forex task, same tools, four memory architectures (BA-HAM, Budgeted Retrieval, HiAgent, APC).",
        ),
        (
            "3. Measure the trade-off:",
            " success, delayed recall, tokens, CNS. When quality matches, tokens are the result.",
        ),
        (
            "4. Ablate the parts:",
            " supporting store knockouts for controller, fact index, plan-cache, and archive.",
        ),
        (
            "5. Primary experiment:",
            " live MetaTrader 5 forex agent (step50_live), not document QA.",
        ),
    ]
    for label, body in objectives:
        p = tf.add_paragraph()
        p.space_after = Pt(12)
        r1 = p.add_run()
        r1.text = label + " "
        set_font(r1, size_pt=17, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = body
        set_font(r2, size_pt=17)

    add_notes(
        slide_obj,
        "SPEAKER NOTES:\n\n"
        "These objectives answer the questions. Build the artifact. Compare it on the same live forex task. "
        "Measure quality and tokens. Ablate the store. The primary experiment is step50_live.",
    )

    # ==========================================
    # SLIDE 7: Proposed Architecture: BA-HAM
    # ==========================================
    slide5 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide5, "6. Proposed Solution: BA-HAM")

    # Column 1 (Left) - Concept
    col1 = slide5.shapes.add_textbox(
        Inches(0.75), Inches(1.45), Inches(5.4), Inches(3.55)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "System Philosophy"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "Budget-Aware Hierarchical Agent Memory",
        "At each forex step the controller decides: which tier, how much to fetch (k), and how to maintain the store.",
        "Working → controller (route × k × maintain) → context window, under an explicit token budget.",
    ]
    for b in bullets:
        p = tf1.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Column 2 (Right) - Tiers
    col2 = slide5.shapes.add_textbox(
        Inches(6.5), Inches(1.45), Inches(6.1), Inches(3.55)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True

    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "Five Functional Tiers"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    tiers = [
        ("1. Working Memory:", " In-context active execution state & prompt limits."),
        (
            "2. Episodic Memory:",
            " Fine-grained temporal logs of individual tool actions.",
        ),
        (
            "3. Semantic Memory:",
            " Compact, verified Evidence Index of abstracted facts.",
        ),
        ("4. Plan-Cache:", " High-level procedural workflow templates and skeletons."),
        ("5. Archive:", " Deep-horizon compressed memory bank of past trajectories."),
    ]
    for t_lbl, t_desc in tiers:
        p = tf2.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + t_lbl
        set_font(r1, size_pt=15, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = t_desc
        set_font(r2, size_pt=14)

    # Add Speaker Script for Slide 5
    add_notes(
        slide5,
        "SPEAKER NOTES:\n\n"
        "To address these challenges, we designed and developed BA-HAM, which stands for Budget-Aware Hierarchical Agent Memory. "
        "Our core system philosophy is to treat memory management as an active, systems-level resource allocation problem, "
        "completely uncoupling procedural plan reuse from factual delayed recall. We achieve this by structuring memory into "
        "five distinct functional tiers: Working Memory holds the active in-context subgoal state. Episodic Memory logs fine-grained "
        "actions. Semantic Memory maintains a compact, verified index of factual evidence. The Plan-Cache stores generalized "
        "procedural templates, and the Archive compresses ancient history. Point to the figure: five stores, then the controller "
        "chooses route, k, and maintenance, then only that pack enters the context window.",
    )

    # Architecture flow (bottom of slide)
    flow_labels = [
        (0.55, "Working"),
        (2.85, "Episodic"),
        (5.15, "Semantic"),
        (7.45, "Plan-cache"),
        (9.75, "Archive"),
    ]
    for left, label in flow_labels:
        box = slide5.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(left),
            Inches(5.15),
            Inches(2.15),
            Inches(0.55),
        )
        box.fill.solid()
        box.fill.fore_color.rgb = UG_NAVY
        box.line.color.rgb = UG_NAVY
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        set_font(r, name="Arial", size_pt=12, bold=True, color=WHITE)

    ctrl = slide5.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(2.4),
        Inches(5.85),
        Inches(8.5),
        Inches(0.55),
    )
    ctrl.fill.solid()
    ctrl.fill.fore_color.rgb = UG_GOLD
    ctrl.line.color.rgb = UG_GOLD
    tf = ctrl.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Controller  →  route × k × maintain  →  context window (budget)"
    set_font(r, name="Arial", size_pt=14, bold=True, color=UG_NAVY)

    # ==========================================
    # SLIDE 6: Dual Budget-Aware Controllers
    # ==========================================
    slide6 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide6, "7. Dual Control Framework")

    # Left Column - Analytical Utility
    col1 = slide6.shapes.add_textbox(
        Inches(0.75), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "1. Analytical Utility Twin"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    p2 = tf1.add_paragraph()
    p2.space_after = Pt(10)
    r2 = p2.add_run()
    r2.text = "Utility Objective Function:"
    set_font(r2, size_pt=15, bold=True, color=UG_GOLD)

    # Added raw text formula box
    p3 = tf1.add_paragraph()
    p3.space_after = Pt(12)
    r3 = p3.add_run()
    r3.text = "  U(m) = w_s*S(m) + w_r*R(m) - w_c*C(m) - w_risk*K(m)\n"
    set_font(r3, name="Consolas", size_pt=14, bold=True, color=UG_NAVY)

    bullets = [
        "Evaluates items dynamically on Salience (S), Relevance (R), Cost (C), and Contamination Risk (K).",
        "Deterministic, highly interpretable baseline controller.",
        "Guarantees that memory is ranked and selected safely.",
    ]
    for b in bullets:
        p = tf1.add_paragraph()
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=14)

    # Right Column - Learned Policy
    col2 = slide6.shapes.add_textbox(
        Inches(6.98), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True

    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "2. Learned RL Controller"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "A learned policy over the same action space (discrete routing action × retrieval width k × maintenance).",
        "Implements policy optimization via REINFORCE policy gradient.",
        "Safety: hard constraints override the policy to keep the fact index fresh and the archive in budget.",
        "RQ3 result: held-out store protocol, baham matches baham_utility at 1.00/1.00, 19.4 vs 21.8 tokens. Final recall has 0% fallback; mid-horizon is 100% teacher. I do not claim it beat the teacher, and I do not claim live-forex learnability.",
    ]
    for b in bullets:
        p = tf2.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=14)

    # Add Speaker Script for Slide 6
    add_notes(
        slide6,
        "SPEAKER NOTES:\n\n"
        "To govern these tiers under explicit constraints, we propose a dual-control framework. The first is our "
        "'Analytical Utility Twin', which ranks candidate memories using a deterministic utility function. It balances "
        "Salience, semantic Relevance, Token Cost, and Contamination Risk (such as stale or poisoned facts). This twin "
        "is completely transparent and acts as our baseline controller. The second is our learned reinforcement learning "
        "controller. We model memory routing, retrieval width, and archive maintenance as a discrete action space "
        "trained via a REINFORCE policy gradient. To guarantee robust operation, we implement 'Hard Constraints' at the "
        "systems layer. Even if the RL policy samples a suboptimal action, the systems guards deterministically override "
        "the decision to maintain index freshness and enforce archive token budgets. This decouples safety from policy sample efficiency.",
    )

    # ==========================================
    # SLIDE 8: Research Methodology
    # ==========================================
    slide_method = prs.slides.add_slide(blank_layout)
    add_top_bar(slide_method, "8. Research Methodology")

    col1 = slide_method.shapes.add_textbox(
        Inches(0.75), Inches(1.45), Inches(5.8), Inches(5.3)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "Design science + experiment"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(10)
    for label, desc in [
        (
            "Method:",
            " Design-science research (Hevner et al., 2004) with a controlled experiment.",
        ),
        ("Artifact:", " BA-HAM — five-tier store plus a budget-aware controller."),
        (
            "Problem class:",
            " What should enter the context window under an explicit token budget.",
        ),
        ("Build:", " Implement the artifact and a shared MemoryController seam."),
        (
            "Evaluate:",
            " Compare BA-HAM with Budgeted Retrieval, HiAgent, and APC on the same task.",
        ),
    ]:
        p = tf1.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + label + " "
        set_font(r1, size_pt=15, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = desc
        set_font(r2, size_pt=15)

    col2 = slide_method.shapes.add_textbox(
        Inches(6.8), Inches(1.45), Inches(5.8), Inches(5.3)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "How we evaluate"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(10)
    for label, desc in [
        (
            "Primary:",
            " Live MT5 forex agent (step50_live). Cap 50; finished in 7–10 steps.",
        ),
        ("Control:", " Same goal, same tools, only the memory architecture changes."),
        ("Metrics:", " Success, delayed recall, tokens, CNS."),
        ("Supporting:", " Store-level simulator for ablations (RQ2)."),
        ("Not used:", " Document QA is not a thesis goal."),
    ]:
        p = tf2.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + label + " "
        set_font(r1, size_pt=15, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = desc
        set_font(r2, size_pt=15)

    add_notes(
        slide_method,
        "SPEAKER NOTES:\n\n"
        "The method is design science plus a controlled experiment. I build an artifact, BA-HAM, for a class of problems: "
        "what should enter the context window under a token budget. Then I evaluate it. The primary evaluation is a live "
        "MetaTrader 5 agent. Four memory systems, same task, same tools. The simulator is only for knocking out parts of "
        "the store. I do not use document QA.",
    )

    # ==========================================
    # SLIDE 9: Forex protocol (PRIMARY EXPERIMENT)
    # ==========================================
    slide7 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide7, "9. Experiment: Live Forex Protocol")

    col1 = slide7.shapes.add_textbox(
        Inches(0.75), Inches(1.45), Inches(5.8), Inches(5.3)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "Primary experiment"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(10)
    for label, desc in [
        ("Agent:", " Live LLM tool loop on MetaTrader 5 (demo)."),
        (
            "Task (step50_live):",
            " fx050: account baseline, EUR_USD price/RSI/candles, decision. No order.",
        ),
        ("Control:", " Same goal, same tools, four memory architectures."),
        ("Seam:", " MemoryController only — no custom orchestrator."),
        ("Metrics:", " Success, delayed recall, tokens, CNS."),
    ]:
        p = tf1.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + label + " "
        set_font(r1, size_pt=15, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = desc
        set_font(r2, size_pt=15)

    col2 = slide7.shapes.add_textbox(
        Inches(6.8), Inches(1.45), Inches(5.8), Inches(5.3)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "Four architectures"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(10)
    for label, desc in [
        (
            "Budgeted Retrieval:",
            " Adaptive retrieve under the same token cap. No hierarchy.",
        ),
        ("HiAgent:", " Subgoal working memory. Budget-blind."),
        (
            "APC:",
            " Cached plans. Fact-light. On step50_live it was not cheap (27,862 tokens).",
        ),
        ("BA-HAM:", " Five tiers + budget-aware controller."),
        ("Not in this table:", " Document QA is not a thesis goal."),
    ]:
        p = tf2.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + label + " "
        set_font(r1, size_pt=15, bold=True, color=UG_NAVY)
        r2 = p.add_run()
        r2.text = desc
        set_font(r2, size_pt=15)

    add_notes(
        slide7,
        "SPEAKER NOTES:\n\n"
        "This is the experiment. A live MetaTrader 5 agent. Same task for every architecture: fx050, "
        "account baseline, one EUR_USD analysis, no order. The cap is 50 steps; the runs finished in 7–10. "
        "Do not call this long-horizon. Long horizon is the store, up to 32 steps. The only changing part is the memory controller. Budgeted Retrieval tests whether a cap alone is "
        "enough. HiAgent tests structured working memory without a budget. APC tests plan reuse. BA-HAM is tiers plus "
        "a controller. I will not present document QA.",
    )

    # ==========================================
    # SLIDE 9: Experiment 55 results (PRIMARY)
    # ==========================================
    slide10 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide10, "10. Results: step50_live (Forex)")

    col1 = slide10.shapes.add_textbox(
        Inches(0.75), Inches(1.5), Inches(5.3), Inches(5.2)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "Matched quality, lower tokens"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)
    for b in [
        "All four systems score 1.00 success and 1.00 delayed recall. That is a ceiling.",
        "The result is token cost at that matched quality. Total tokens mix fewer steps with cheaper steps.",
        "BA-HAM: 10,430 tokens in 7 steps (1,490 / step) vs 2,563–2,786 / step. Tokens @ H needs traces.",
        "CNS here is 1 / tokens. I do not treat it as a separate quality win.",
        "This measures live MT5 analysis with no order, not trading profit.",
    ]:
        p = tf1.add_paragraph()
        p.space_after = Pt(9)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=14)

    col2 = slide10.shapes.add_textbox(
        Inches(6.2), Inches(1.5), Inches(6.5), Inches(5.2)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "step50_live (MT5; finished in 7–10 steps)"
    set_font(r, name="Arial", size_pt=18, bold=True, color=UG_NAVY)
    p.space_after = Pt(10)
    for r_t in [
        "Architecture          Tokens  Steps  Tok/step    CNS",
        "----------------------------------------------------",
        "BA-HAM (Ours)         10,430      7     1,490  0.000096",
        "Budgeted Retrieval    20,504      8     2,563  0.000049",
        "HiAgent               27,763     10     2,776  0.000036",
        "APC                   27,862     10     2,786  0.000036",
    ]:
        p = tf2.add_paragraph()
        p.space_after = Pt(5)
        r = p.add_run()
        r.text = r_t
        set_font(r, name="Consolas", size_pt=13, color=CHARCOAL)

    add_notes(
        slide10,
        "SPEAKER NOTES:\n\n"
        "This is the main table from the live step50_live run. Quality is the same, tokens are not. BA-HAM finishes at 10,430 tokens in 7 steps. "
        "That is 62.4 percent below HiAgent, but total tokens mix fewer calls with cheaper calls. Tokens/step is 1,490 versus 2,563 to 2,786, so the gap is not only early finish. "
        "Tokens @ H is the prefix through the shortest completed run; this artifact has no per-step traces. "
        "If asked about CNS, say: when success is one for everyone, CNS is just one over tokens. "
        "If asked about profit, say: this is a memory experiment on a demo account.",
    )

    # ==========================================
    # SLIDE 10: How to defend the forex result
    # ==========================================
    slide11 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide11, "11. How to Read the Forex Result")

    col1 = slide11.shapes.add_textbox(
        Inches(0.75), Inches(1.5), Inches(5.8), Inches(5.2)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "What we claim"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)
    for b in [
        "On this live agent, BA-HAM keeps the same success and recall while putting less into the context window.",
        "Budgeted Retrieval has a cap but no hierarchy or controller, so it still spends more tokens.",
        "HiAgent structures memory but is budget-blind, so it is the most expensive.",
        "HiAgent and APC both spend about 27.8k tokens in 10 steps; BA-HAM is cheaper per step (1,490 vs ~2,780) and finishes earlier.",
    ]:
        p = tf1.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    col2 = slide11.shapes.add_textbox(
        Inches(6.8), Inches(1.5), Inches(5.8), Inches(5.2)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "What we do not claim"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)
    for b in [
        "We do not rank quality. Everyone scored 1.00.",
        "We do not claim financial return.",
        "We do not claim lower wall-clock latency.",
        "step50_live finished in 7–10 steps. It is not a long-horizon result.",
    ]:
        p = tf2.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    add_notes(
        slide11,
        "SPEAKER NOTES:\n\n"
        "Say this slide slowly. The committee will try to hear a quality win. There is none. They may also hear a long-horizon win. "
        "There is none on this task: it finished in 7–10 steps. Fifty is the cap. Long horizon is the store, up to 32 steps. "
        "If they ask for a longer live loop, point to the designed multi-phase forex JSONL and say it has not been run as this table.",
    )

    # ==========================================
    # SLIDE 12: Ablation Studies
    # ==========================================
    slide12 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide12, "12. Supporting: Store Ablation")

    # Column 1 (Left)
    col1 = slide12.shapes.add_textbox(
        Inches(0.75), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "Supporting simulator (not step50_live)"
    set_font(r, name="Arial", size_pt=18, bold=True, color=UG_NAVY)
    p.space_after = Pt(10)

    for r_t in [
        "Knockout         Recall   Tokens    Role",
        "---------------------------------------------",
        "Full BA-HAM       1.00      473     baseline",
        "No controller     1.00    1,230     +160% cost",
        "No fact index     0.15      410     recall drop",
        "No plan-cache     1.00      680     +43% cost",
    ]:
        p = tf1.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = r_t
        set_font(r, name="Consolas", size_pt=13, color=CHARCOAL)

    # Column 2 (Right)
    col2 = slide12.shapes.add_textbox(
        Inches(6.98), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True

    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "How to say this"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "Controller is the cost lever. Fact index is the recall lever.",
        "No archive: late-stage misses on the longest (~32-step) tasks.",
        "These numbers are store-level. I do not claim every tier is necessary on the live forex run.",
    ]
    for b in bullets:
        p = tf2.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Add Speaker Script for Slide 12
    add_notes(
        slide12,
        "SPEAKER NOTES:\n\n"
        "RQ2 is supporting. If they ask why this is not on MT5, say: the live run holds the architecture fixed and compares "
        "systems; the knockouts isolate parts of the store. Controller off: cost goes up. Fact index off: recall goes down. "
        "Plan-cache and archive matter on repeated and very long tasks. I will not say every tier is strictly necessary on forex.",
    )

    # ==========================================
    # SLIDE 13: Critical Academic Discussion
    # ==========================================
    slide13 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide13, "13. Discussion & Limitations")

    # Column 1 (Left)
    col1 = slide13.shapes.add_textbox(
        Inches(0.75), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "Evaluation Boundaries"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "step50_live ceiling: every architecture scores 1.00. The claim is tokens, not quality rank.",
        "One completed four-way live task. Repeat-run protocol: bash scripts/run_defense_forex_eval.sh (fx055 + delayed recall, including baham_utility).",
    ]
    for b in bullets:
        p = tf1.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Column 2 (Right)
    col2 = slide13.shapes.add_textbox(
        Inches(6.98), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True

    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "Operational Metrics"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "Tokens are not latency, and they are not provider billing.",
        "step50_live is live MT5 analysis with no order. It is not financial profitability.",
    ]
    for b in bullets:
        p = tf2.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Add Speaker Script for Slide 13
    add_notes(
        slide13,
        "SPEAKER NOTES:\n\n"
        "The live result has a ceiling. I say that first. Tokens are the result. I do not claim profit or lower latency. "
        "If they ask about the simulator, it is a supporting check, not the thesis experiment.",
    )

    # ==========================================
    # SLIDE 14: Conclusions & Future Work
    # ==========================================
    slide14 = prs.slides.add_slide(blank_layout)
    add_top_bar(slide14, "14. Conclusions & Future Work")

    # Column 1 (Left)
    col1 = slide14.shapes.add_textbox(
        Inches(0.75), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf1 = col1.text_frame
    tf1.word_wrap = True

    p = tf1.paragraphs[0]
    r = p.add_run()
    r.text = "Key Contributions"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "Formulated agent memory management as a budgeted hierarchical control problem.",
        "Designed and implemented BA-HAM, integrating five functional tiers with dual control.",
        "On step50_live, matched 1.00 quality at 10,430 tokens: 62.4% below HiAgent, 49.1% below Budgeted Retrieval, 62.6% below APC.",
    ]
    for b in bullets:
        p = tf1.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Column 2 (Right)
    col2 = slide14.shapes.add_textbox(
        Inches(6.98), Inches(1.6), Inches(5.6), Inches(5.0)
    )
    tf2 = col2.text_frame
    tf2.word_wrap = True

    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "Future Directions"
    set_font(r, name="Arial", size_pt=20, bold=True, color=UG_NAVY)
    p.space_after = Pt(12)

    bullets = [
        "Repeat the live forex comparison on more pairs, seeds, and the multi-phase audit tasks.",
        "A recall family, live or store, where quality can move, and a live loop whose repeat-run ids actually vary.",
        "Public agent suites (for example SWE-bench) if we extend beyond forex.",
    ]
    for b in bullets:
        p = tf2.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run()
        r.text = "• " + b
        set_font(r, size_pt=15)

    # Add Speaker Script for Slide 14
    add_notes(
        slide14,
        "SPEAKER NOTES:\n\n"
        "Close on forex. Memory is a budgeted control problem. BA-HAM is five tiers plus a controller. On the live MT5 "
        "agent, quality matched, tokens fell. I am happy to take questions.",
    )

    # ==========================================
    # SLIDE 15: References
    # ==========================================
    slide_ref = prs.slides.add_slide(blank_layout)
    add_top_bar(slide_ref, "15. Selected References")

    txBox = slide_ref.shapes.add_textbox(
        Inches(0.75), Inches(1.45), Inches(11.833), Inches(5.5)
    )
    tf = txBox.text_frame
    tf.word_wrap = True
    refs = [
        "Hevner, A. R., March, S. T., Park, J., & Ram, S. (2004). Design Science in Information Systems Research. MIS Quarterly.",
        "Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.",
        "Kamthan, A. (2026, 27 June). AB-RAG: Adaptive Budgeted Retrieval-Augmented Generation. arXiv:2606.29090. Mechanism alignment for Budgeted Retrieval, not a reproduced paper.",
        "Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning.",
        "Hu, Y., et al. (2025). HiAgent: Hierarchical Working Memory Management for Solving Long-Horizon Agent Tasks with Large Language Model.",
        "Zhang, J., et al. (2025/2026). Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents.",
        "Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. arXiv:2310.08560.",
        "Liu, N. F., et al. (2024). Lost in the Middle: How Language Models Use Long Contexts.",
    ]
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Primary comparison: BA-HAM vs Budgeted Retrieval, HiAgent, and APC on the same live MT5 forex task."
    set_font(r, size_pt=15, italic=True, color=UG_NAVY)
    p.space_after = Pt(14)
    for i, ref in enumerate(refs, 1):
        p = tf.add_paragraph()
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = f"{i}.  {ref}"
        set_font(r, size_pt=15)

    add_notes(
        slide_ref,
        "SPEAKER NOTES:\n\n"
        "These are the key references. Lewis et al. provide the RAG foundation. Kamthan 2026, AB-RAG, is the closest "
        "alignment for our Budgeted Retrieval baseline. Hu et al. 2025 is HiAgent, and Zhang et al. is Agentic Plan Caching. "
        "MemGPT and Lost in the Middle frame why carrying full history in context fails. We compare BA-HAM against "
        "Budgeted Retrieval, HiAgent, and APC under the same budgets. Thank you very much, and I am now open to your questions.",
    )

    # Save presentation
    prs.save("docs/BAHAM_Thesis_Defense.pptx")
    print("Presentation created successfully as docs/BAHAM_Thesis_Defense.pptx")


if __name__ == "__main__":
    main()
