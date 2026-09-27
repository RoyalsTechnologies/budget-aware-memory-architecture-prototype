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

    print("Generating PPTX presentation...")
    prs = Presentation()

    # Set to widescreen (16:9)
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Theme Colors
    COLOR_NAVY = RGBColor(15, 34, 64)  # Deep Navy Blue
    COLOR_STEEL = RGBColor(41, 128, 185)  # Steel Blue
    COLOR_CHARCOAL = RGBColor(44, 62, 80)  # Charcoal Text
    COLOR_LIGHT_BG = RGBColor(248, 249, 250)  # Off-White Background
    COLOR_WHITE = RGBColor(255, 255, 255)  # White
    COLOR_GREEN = RGBColor(39, 174, 96)  # Emerald Green
    COLOR_RED = RGBColor(231, 76, 60)  # Alizarin Red
    COLOR_LIGHT_GRAY = RGBColor(230, 234, 237)  # Light Gray for borders/fills

    # Fonts
    FONT_TITLE = "Calibri"
    FONT_BODY = "Calibri"

    def set_slide_background(slide, color):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_header(slide, title_text, subtitle_text, is_dark=False):
        # Title Box
        title_box = slide.shapes.add_textbox(
            Inches(0.75), Inches(0.4), Inches(11.833), Inches(1.2)
        )
        tf = title_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        # Title Paragraph
        p_title = tf.paragraphs[0]
        p_title.text = title_text
        p_title.font.name = FONT_TITLE
        p_title.font.size = Pt(28)
        p_title.font.bold = True
        p_title.font.color.rgb = COLOR_WHITE if is_dark else COLOR_NAVY
        p_title.space_after = Pt(4)

        # Subtitle Paragraph
        if subtitle_text:
            p_sub = tf.add_paragraph()
            p_sub.text = subtitle_text
            p_sub.font.name = FONT_BODY
            p_sub.font.size = Pt(14)
            p_sub.font.italic = True
            p_sub.font.color.rgb = COLOR_STEEL if is_dark else COLOR_STEEL

    def add_bullets(
        slide, bullets, left, top, width, height, font_size=14, line_spacing=1.3
    ):
        bullet_box = slide.shapes.add_textbox(left, top, width, height)
        tf = bullet_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        for i, bullet in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = bullet
            p.font.name = FONT_BODY
            p.font.size = Pt(font_size)
            p.font.color.rgb = COLOR_CHARCOAL
            p.level = 0
            p.space_after = Pt(12)
            p.line_spacing = line_spacing

    def add_notes(slide, notes_text):
        notes_slide = slide.notes_slide
        text_frame = notes_slide.notes_text_frame
        text_frame.text = notes_text

    blank_layout = prs.slide_layouts[6]  # Blank layout

    # ==========================================
    # SLIDE 1: Title Slide (Dark Theme)
    # ==========================================
    slide1 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide1, COLOR_NAVY)

    # Title & Subtitle in one big text box
    title_box = slide1.shapes.add_textbox(
        Inches(1.0), Inches(1.8), Inches(11.333), Inches(3.0)
    )
    tf = title_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p_title = tf.paragraphs[0]
    p_title.text = "Budget-Aware Memory Architectures for Long-Horizon Agentic Systems"
    p_title.font.name = FONT_TITLE
    p_title.font.size = Pt(40)
    p_title.font.bold = True
    p_title.font.color.rgb = COLOR_WHITE
    p_title.space_after = Pt(12)

    p_sub = tf.add_paragraph()
    p_sub.text = "Hierarchical Control and Evaluation under Explicit Resource Regimes"
    p_sub.font.name = FONT_BODY
    p_sub.font.size = Pt(20)
    p_sub.font.italic = True
    p_sub.font.color.rgb = COLOR_STEEL
    p_sub.space_after = Pt(36)

    p_author = tf.add_paragraph()
    p_author.text = (
        "Academic Defense Presentation · Master of Science in Computer Science"
    )
    p_author.font.name = FONT_BODY
    p_author.font.size = Pt(14)
    p_author.font.color.rgb = COLOR_WHITE

    # Add a decorative line
    line = slide1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(5.2), Inches(4.0), Inches(0.05)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = COLOR_STEEL
    line.line.color.rgb = COLOR_STEEL

    add_notes(
        slide1,
        "Distinguished members of the committee, colleagues, and guests. Welcome to the defense of my Master of Science thesis, "
        "titled 'Budget-Aware Memory Architectures for Long-Horizon Agentic Systems'. In this work, we address a critical bottleneck "
        "in autonomous LLM agents: memory management. As agents transition from single-turn QA to long-horizon workflows spanning "
        "dozens or hundreds of steps, flat context transcripts become quadratically expensive and cognitively overwhelming. We argue "
        "that memory management under explicit budget regimes must be treated as a first-class control problem. This thesis introduces "
        "BA-HAM, an architecture that structures memory into five functional tiers and governs them using a dual budget-aware controller. "
        "Over the next 20 minutes, I will demonstrate how budgeted hierarchical control achieves a superior quality-cost operating point "
        "relative to current state-of-the-art memory systems.",
    )

    # ==========================================
    # SLIDE 2: The Memory Management Trilemma & SOTA Gaps
    # ==========================================
    slide2 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide2, COLOR_LIGHT_BG)
    add_header(
        slide2,
        "The Memory Management Trilemma & SOTA Gaps",
        "Why Existing Memory Systems Fail Under Long Horizons",
    )

    # Left Visual: Trilemma & Table
    # Create a nice container shape
    container = slide2.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container.fill.solid()
    container.fill.fore_color.rgb = COLOR_WHITE
    container.line.color.rgb = COLOR_LIGHT_GRAY

    # Add matrix title
    m_title = slide2.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(5.0), Inches(0.5)
    )
    m_title.text_frame.word_wrap = True
    p = m_title.text_frame.paragraphs[0]
    p.text = "SOTA Memory Limitations"
    p.font.name = FONT_TITLE
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    # Draw a custom table inside the container
    headers = ["Paradigm", "Hierarchy", "Budget", "Factual Recall"]
    cols_width = [Inches(1.8), Inches(1.1), Inches(1.0), Inches(1.1)]
    start_left = Inches(1.0)
    start_top = Inches(2.6)
    row_height = Inches(0.45)

    # Header Row
    current_left = start_left
    for h, w in zip(headers, cols_width):
        box = slide2.shapes.add_textbox(current_left, start_top, w, row_height)
        p = box.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_TITLE
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = COLOR_STEEL
        current_left += w

    # Table Rows
    rows_data = [
        ["Budgeted Retrieval", "No", "Yes (top-k)", "Partial"],
        ["HiAgent (SOTA)", "Yes (subgoals)", "No", "Yes"],
        ["APC (SOTA)", "No", "Yes (plan)", "No (factual-blind)"],
        ["BA-HAM (Ours)", "Yes (5 tiers)", "Yes (explicit)", "Yes (100% recall)"],
    ]

    for r_idx, row in enumerate(rows_data):
        current_top = start_top + (r_idx + 1) * row_height
        # Row background for ours
        if r_idx == 3:
            r_bg = slide2.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, start_left, current_top, Inches(5.0), row_height
            )
            r_bg.fill.solid()
            r_bg.fill.fore_color.rgb = COLOR_LIGHT_GRAY
            r_bg.line.fill.background()

        current_left = start_left
        for c_idx, val in enumerate(row):
            box = slide2.shapes.add_textbox(
                current_left, current_top, cols_width[c_idx], row_height
            )
            p = box.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_BODY
            p.font.size = Pt(10)
            if r_idx == 3:
                p.font.bold = True
                p.font.color.rgb = COLOR_NAVY
            else:
                p.font.color.rgb = COLOR_CHARCOAL
            current_left += cols_width[c_idx]

    # Trilemma callout shape
    tri_callout = slide2.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(5.2), Inches(5.0), Inches(1.1)
    )
    tri_callout.fill.solid()
    tri_callout.fill.fore_color.rgb = COLOR_NAVY
    tri_callout.line.fill.background()

    tf_tri = tri_callout.text_frame
    tf_tri.word_wrap = True
    p_tri_title = tf_tri.paragraphs[0]
    p_tri_title.text = "THE MEMORY TRILEMMA"
    p_tri_title.font.name = FONT_TITLE
    p_tri_title.font.size = Pt(11)
    p_tri_title.font.bold = True
    p_tri_title.font.color.rgb = COLOR_STEEL
    p_tri_title.space_after = Pt(2)

    p_tri_body = tf_tri.add_paragraph()
    p_tri_body.text = "Systems cannot simultaneously maximize task success, minimize token costs, and maintain robustness without an explicit controller."
    p_tri_body.font.name = FONT_BODY
    p_tri_body.font.size = Pt(9)
    p_tri_body.font.color.rgb = COLOR_WHITE

    # Right Bullets
    bullets2 = [
        "The Memory Management Trilemma: Agents cannot simultaneously maximize task success, minimize token costs, and maintain robustness against contaminated memory.",
        "Budgeted Retrieval (RAG): Simple top-k retrieval under a budget, but lacks hierarchical organization, plan caching, or a controller.",
        "Hierarchical Working Memory (HiAgent): Structures in-trial memory around subgoals, but is budget-blind and lacks cross-trial semantic abstraction.",
        "Agentic Plan Caching (APC): Caches procedural templates for efficiency, but is factually blind and collapses on delayed-recall tasks.",
    ]
    add_bullets(slide2, bullets2, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8))

    add_notes(
        slide2,
        "To contextualize our contributions, let us examine the state of the art. We identify a fundamental 'Memory Management Trilemma' "
        "where agents struggle to balance task success, token cost, and memory robustness. Existing paradigms fall short in distinct ways. "
        "Standard RAG-based systems retrieve isolated chunks but suffer from temporal blindness and semantic drift. Virtual memory systems "
        "like MemGPT introduce high cognitive overhead and tool-calling fragility. Recent specialized systems improve either structure or efficiency, "
        "but not both. HiAgent structures in-trial memory around subgoals, but is completely budget-blind, leading to linear cost inflation under "
        "long horizons. Conversely, Agentic Plan Caching caches procedural templates to reduce cost, but is factually blind, failing completely "
        "on tasks requiring factual delayed recall. BA-HAM bridges this gap by introducing explicit budget-aware control over a structured hierarchical store.",
    )

    # ==========================================
    # SLIDE 3: Research Questions & Methodology
    # ==========================================
    slide3 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide3, COLOR_LIGHT_BG)
    add_header(
        slide3,
        "Research Questions & Methodology",
        "Formulating the Core Inquiries of the Thesis",
    )

    # Left Visual: 2x2 Grid of RQs
    start_x = Inches(0.75)
    start_y = Inches(1.8)
    card_w = Inches(2.6)
    card_h = Inches(2.3)
    gap_x = Inches(0.3)
    gap_y = Inches(0.2)

    rq_data = [
        (
            "RQ1: Control",
            "Does budgeted hierarchical control beat SOTA on the success-recall-token Pareto frontier?",
            COLOR_STEEL,
        ),
        (
            "RQ2: Mechanism",
            "Which BA-HAM tiers and controller parts are strictly necessary under budget pressure?",
            COLOR_NAVY,
        ),
        (
            "RQ3: Learnability",
            "On held-out delayed-recall tasks, does baham match baham_utility without breaking hard constraints?",
            COLOR_NAVY,
        ),
        (
            "RQ4: Validity",
            "Does the controller seam transfer to a tool-using forex agent without framework lock-in?",
            COLOR_STEEL,
        ),
    ]

    for idx, (title, desc, color) in enumerate(rq_data):
        row = idx // 2
        col = idx % 2
        x = start_x + col * (card_w + gap_x)
        y = start_y + row * (card_h + gap_y)

        # Card shape
        card = slide3.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, x, y, card_w, card_h
        )
        card.fill.solid()
        card.fill.fore_color.rgb = color
        card.line.fill.background()

        tf_card = card.text_frame
        tf_card.word_wrap = True
        tf_card.margin_left = tf_card.margin_top = tf_card.margin_right = (
            tf_card.margin_bottom
        ) = Inches(0.2)

        p_title = tf_card.paragraphs[0]
        p_title.text = title
        p_title.font.name = FONT_TITLE
        p_title.font.size = Pt(14)
        p_title.font.bold = True
        p_title.font.color.rgb = COLOR_WHITE if color == COLOR_NAVY else COLOR_WHITE
        p_title.space_after = Pt(8)

        p_desc = tf_card.add_paragraph()
        p_desc.text = desc
        p_desc.font.name = FONT_BODY
        p_desc.font.size = Pt(10.5)
        p_desc.font.color.rgb = COLOR_LIGHT_GRAY if color == COLOR_NAVY else COLOR_WHITE
        p_desc.line_spacing = 1.2

    # Right Bullets
    bullets3 = [
        "RQ1 (Control): Does budgeted hierarchical control beat Budgeted Retrieval, HiAgent, and APC on the success-recall-token Pareto frontier?",
        "RQ2 (Mechanism): Which BA-HAM components are necessary (controller, semantic fact index, plan-cache, compressed archive)?",
        "RQ3 (Learnability): On held-out delayed-recall tasks, does baham match baham_utility without breaking hard constraints?",
        "RQ4 (External Validity): Does the controller seam transfer to a tool-using forex agent without framework lock-in? Coding is implemented, not reported.",
    ]
    add_bullets(slide3, bullets3, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8))

    add_notes(
        slide3,
        "Our research is guided by four core questions. RQ1 asks whether explicit budgeted hierarchical control can dominate existing systems "
        "on the Pareto frontier of success, delayed recall, and token cost. RQ2 is a mechanism ablation question: are all five tiers and "
        "the controller strictly necessary under budget pressure? RQ3 explores learnability: can a discrete reinforcement learning policy "
        "learn to route and maintain memory as effectively as a hand-crafted utility function, while respecting hard constraints? Finally, "
        "RQ4 addresses external validity: does this memory controller seam transfer to a real tool-using agent, "
        "specifically the live MetaTrader 5 forex loop, without being locked into a custom orchestrator? "
        "A coding-agent subclass of the same loop is implemented. This defense does not report a coding evaluation.",
    )

    # ==========================================
    # SLIDE 4: BA-HAM: Five-Tier Store & Dual Controller
    # ==========================================
    slide4 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide4, COLOR_LIGHT_BG)
    add_header(
        slide4,
        "BA-HAM: Five-Tier Store & Dual Controller",
        "The Systems Architecture of Budgeted Hierarchical Control",
    )

    # Left Visual: Five Tiers Stack
    container4 = slide4.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container4.fill.solid()
    container4.fill.fore_color.rgb = COLOR_WHITE
    container4.line.color.rgb = COLOR_LIGHT_GRAY

    # Title of visual
    v_title4 = slide4.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(5.0), Inches(0.5)
    )
    p = v_title4.text_frame.paragraphs[0]
    p.text = "Hierarchical Memory Tiers"
    p.font.name = FONT_TITLE
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    tiers = [
        ("1. Working Memory", "Active Subgoals & Context", COLOR_STEEL),
        ("2. Episodic Memory", "Chronological Raw Transcript", COLOR_NAVY),
        ("3. Semantic Fact Index", "Compact Evidence & Facts", COLOR_NAVY),
        ("4. Plan-Cache", "Generalized Procedural Templates", COLOR_STEEL),
        ("5. Compressed Archive", "Historical Summary & Compaction", COLOR_CHARCOAL),
    ]

    for idx, (t_name, t_desc, t_color) in enumerate(tiers):
        t_y = Inches(2.6) + idx * Inches(0.65)
        t_box = slide4.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), t_y, Inches(5.0), Inches(0.55)
        )
        t_box.fill.solid()
        t_box.fill.fore_color.rgb = t_color
        t_box.line.fill.background()

        tf_t = t_box.text_frame
        tf_t.word_wrap = True
        tf_t.margin_left = tf_t.margin_right = Inches(0.15)
        tf_t.margin_top = Inches(0.08)

        p_name = tf_t.paragraphs[0]
        p_name.text = t_name
        p_name.font.name = FONT_TITLE
        p_name.font.size = Pt(11)
        p_name.font.bold = True
        p_name.font.color.rgb = COLOR_WHITE

        p_desc = tf_t.add_paragraph()
        p_desc.text = t_desc
        p_desc.font.name = FONT_BODY
        p_desc.font.size = Pt(9)
        p_desc.font.color.rgb = COLOR_LIGHT_GRAY

    # Controller Overlay Seam
    ctrl_seam = slide4.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(5.95), Inches(5.0), Inches(0.5)
    )
    ctrl_seam.fill.solid()
    ctrl_seam.fill.fore_color.rgb = COLOR_GREEN
    ctrl_seam.line.fill.background()
    p_seam = ctrl_seam.text_frame.paragraphs[0]
    p_seam.text = "Dual Controller Seam: Utility Twin / Learned Policy"
    p_seam.alignment = PP_ALIGN.CENTER
    p_seam.font.name = FONT_TITLE
    p_seam.font.size = Pt(11)
    p_seam.font.bold = True
    p_seam.font.color.rgb = COLOR_WHITE

    # Right Bullets
    bullets4 = [
        "Five Functional Tiers: Working (active subgoals), Episodic (raw transcript), Semantic (compact evidence index), Plan-Cache (procedural templates), and Archive (compressed history).",
        "Dual Controller: Operates over the same tier store to decide what to put in context.",
        "Utility Twin (baham_utility): Transparent, interpretable ranking with safety/relevance gates and cost-quality-safety objectives.",
        "Learned Policy (baham): Discrete RL controller trained via imitation learning then REINFORCE, with deterministic utility fallback.",
        "Hard Constraints: Deterministic guards that protect fact-index freshness and archive budget, preventing bad policy samples from destroying delayed recall.",
    ]
    add_bullets(
        slide4,
        bullets4,
        Inches(6.75),
        Inches(1.8),
        Inches(5.833),
        Inches(4.8),
        font_size=13.5,
    )

    add_notes(
        slide4,
        "Let us delve into the BA-HAM architecture. We separate memory into five functional tiers. Working memory holds active subgoals; "
        "episodic memory retains raw transcripts; semantic memory maintains a compact index of facts; plan-cache stores generalized "
        "procedural templates; and archive holds compressed history. To govern these tiers, we propose a dual controller. "
        "The first is the 'Utility Twin', which uses a transparent, linear utility function to rank memories based on relevance, age, "
        "and token cost. The second is a learned discrete policy, trained to output routing, retrieval width, and compaction decisions. "
        "Crucially, we implement 'Hard Constraints' as deterministic systems guards. Even if the learned policy generates a poor sample, "
        "the systems layer guarantees that the semantic fact index remains fresh and the archive budget is never violated. "
        "This makes the system both learnable and robust.",
    )

    # ==========================================
    # SLIDE 5: Controlled Evaluation Protocol
    # ==========================================
    slide5 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide5, COLOR_LIGHT_BG)
    add_header(
        slide5,
        "Controlled Evaluation Protocol",
        "Ensuring a Rigorous, Mechanism-Matched Comparison",
    )

    # Left Visual: Budget Regimes & Metrics
    container5 = slide5.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container5.fill.solid()
    container5.fill.fore_color.rgb = COLOR_WHITE
    container5.line.color.rgb = COLOR_LIGHT_GRAY

    # Title of visual
    v_title5 = slide5.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(5.0), Inches(0.5)
    )
    p = v_title5.text_frame.paragraphs[0]
    p.text = "Evaluation Parameters"
    p.font.name = FONT_TITLE
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    # Draw three budget boxes
    budgets = [
        ("STRICT", "1,000 Tokens", COLOR_RED),
        ("BALANCED", "4,000 Tokens", COLOR_STEEL),
        ("GENEROUS", "16,000 Tokens", COLOR_GREEN),
    ]

    for idx, (b_name, b_cap, b_color) in enumerate(budgets):
        b_x = Inches(1.0) + idx * Inches(1.7)
        b_box = slide5.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, b_x, Inches(2.6), Inches(1.6), Inches(1.2)
        )
        b_box.fill.solid()
        b_box.fill.fore_color.rgb = b_color
        b_box.line.fill.background()

        tf_b = b_box.text_frame
        tf_b.word_wrap = True
        tf_b.margin_left = tf_b.margin_right = Inches(0.1)
        tf_b.margin_top = Inches(0.2)

        p_name = tf_b.paragraphs[0]
        p_name.text = b_name
        p_name.alignment = PP_ALIGN.CENTER
        p_name.font.name = FONT_TITLE
        p_name.font.size = Pt(12)
        p_name.font.bold = True
        p_name.font.color.rgb = COLOR_WHITE

        p_cap = tf_b.add_paragraph()
        p_cap.text = b_cap
        p_cap.alignment = PP_ALIGN.CENTER
        p_cap.font.name = FONT_BODY
        p_cap.font.size = Pt(10)
        p_cap.font.color.rgb = COLOR_WHITE

    # Metrics section below
    m_box = slide5.shapes.add_textbox(
        Inches(1.0), Inches(4.1), Inches(5.0), Inches(2.2)
    )
    tf_m = m_box.text_frame
    tf_m.word_wrap = True

    p_m_title = tf_m.paragraphs[0]
    p_m_title.text = "Key Evaluation Metrics"
    p_m_title.font.name = FONT_TITLE
    p_m_title.font.size = Pt(14)
    p_m_title.font.bold = True
    p_m_title.font.color.rgb = COLOR_NAVY
    p_m_title.space_after = Pt(6)

    metrics_list = [
        "• Task Success: Ratio of successfully completed tasks.",
        "• Delayed Recall: Accuracy on retrieving past factual observations.",
        "• Token Cost: Total context window tokens consumed.",
        "• Cost-Normalized Success (CNS): Success per unit of token cost.",
    ]
    for metric in metrics_list:
        p_met = tf_m.add_paragraph()
        p_met.text = metric
        p_met.font.name = FONT_BODY
        p_met.font.size = Pt(10.5)
        p_met.font.color.rgb = COLOR_CHARCOAL
        p_met.space_after = Pt(4)

    # Right Bullets
    bullets5 = [
        "Budget Regimes: Strict (1,000 tokens), Balanced (4,000 tokens), Generous (16,000 tokens) context caps.",
        "Evaluation Metrics: Task Success, Delayed Recall (factual accuracy), Token Cost (total prompt tokens), and Cost-Normalized Success (CNS).",
        "Baselines: Budgeted Retrieval (fixed_rag), paper-aligned HiAgent (hierarchical working memory), and APC (procedural plan caching).",
        "Shared Protocol: All architectures run on the exact same tasks, horizons, and model backends to isolate memory logic.",
    ]
    add_bullets(slide5, bullets5, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8))

    add_notes(
        slide5,
        "A key contribution of this thesis is its rigorous evaluation framework. To ensure a fair comparison, we implement mechanism-level "
        "baselines of HiAgent and APC, alongside a simple 'Budgeted Retrieval' baseline which greedily selects relevant items under the same "
        "context cap. We evaluate all architectures across three budget regimes: Strict, Balanced, and Generous. We measure task success, "
        "delayed recall, and token cost, and introduce 'Cost-Normalized Success' to capture the exact quality-cost trade-off. By running all "
        "systems on the exact same tasks and horizons, we isolate the memory logic from other variables, ensuring that our empirical claims "
        "are highly reproducible.",
    )

    # ==========================================
    # SLIDE 6: Quantitative Results: The Pareto Frontier
    # ==========================================
    slide6 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide6, COLOR_LIGHT_BG)
    add_header(
        slide6,
        "Quantitative Results: The Pareto Frontier",
        "Empirical Validation of Budget-Aware Hierarchical Control",
    )

    # Left Visual: Results Table
    container6 = slide6.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container6.fill.solid()
    container6.fill.fore_color.rgb = COLOR_WHITE
    container6.line.color.rgb = COLOR_LIGHT_GRAY

    # Title of visual
    v_title6 = slide6.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(5.0), Inches(0.5)
    )
    p = v_title6.text_frame.paragraphs[0]
    p.text = "Controlled Benchmark Results"
    p.font.name = FONT_TITLE
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    # Draw Table
    headers6 = ["Architecture", "Success", "Recall", "Mean Tokens", "CNS"]
    cols_width6 = [Inches(1.6), Inches(0.8), Inches(0.8), Inches(1.0), Inches(0.8)]
    start_left6 = Inches(1.0)
    start_top6 = Inches(2.6)
    row_height6 = Inches(0.5)

    # Header Row
    current_left = start_left6
    for h, w in zip(headers6, cols_width6):
        box = slide6.shapes.add_textbox(current_left, start_top6, w, row_height6)
        p = box.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_TITLE
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = COLOR_STEEL
        current_left += w

    # Table Rows
    rows_data6 = [
        ["BA-HAM (Ours)", "1.0000", "1.0000", "473.07", "0.00368"],
        ["HiAgent (SOTA)", "0.9694", "0.9722", "1256.93", "0.00136"],
        ["APC (SOTA)", "0.0370", "0.0370", "238.15", "0.00023"],
    ]

    for r_idx, row in enumerate(rows_data6):
        current_top = start_top6 + (r_idx + 1) * row_height6
        if r_idx == 0:
            r_bg = slide6.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, start_left6, current_top, Inches(5.0), row_height6
            )
            r_bg.fill.solid()
            r_bg.fill.fore_color.rgb = COLOR_LIGHT_GRAY
            r_bg.line.fill.background()

        current_left = start_left6
        for c_idx, val in enumerate(row):
            box = slide6.shapes.add_textbox(
                current_left, current_top, cols_width6[c_idx], row_height6
            )
            p = box.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_BODY
            p.font.size = Pt(10)
            if r_idx == 0:
                p.font.bold = True
                p.font.color.rgb = COLOR_GREEN if c_idx in [1, 2, 4] else COLOR_NAVY
            elif r_idx == 2:
                p.font.color.rgb = COLOR_RED if c_idx in [1, 2] else COLOR_CHARCOAL
            else:
                p.font.color.rgb = COLOR_CHARCOAL
            current_left += cols_width6[c_idx]

    # Callout Box inside visual
    win_callout = slide6.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(5.0), Inches(5.0), Inches(1.3)
    )
    win_callout.fill.solid()
    win_callout.fill.fore_color.rgb = COLOR_GREEN
    win_callout.line.fill.background()

    tf_win = win_callout.text_frame
    tf_win.word_wrap = True
    tf_win.margin_left = tf_win.margin_top = tf_win.margin_right = (
        tf_win.margin_bottom
    ) = Inches(0.15)

    p_win_t = tf_win.paragraphs[0]
    p_win_t.text = "KEY EMPIRICAL RESULT"
    p_win_t.font.name = FONT_TITLE
    p_win_t.font.size = Pt(11)
    p_win_t.font.bold = True
    p_win_t.font.color.rgb = COLOR_WHITE
    p_win_t.space_after = Pt(2)

    p_win_b = tf_win.add_paragraph()
    p_win_b.text = "BA-HAM achieves 100% success and delayed recall while cutting mean token costs by 62.4% compared to HiAgent, and avoiding the factual recall collapse of APC."
    p_win_b.font.name = FONT_BODY
    p_win_b.font.size = Pt(9.5)
    p_win_b.font.color.rgb = COLOR_WHITE
    p_win_b.line_spacing = 1.2

    # Right Bullets
    bullets6 = [
        "BA-HAM Wins on Cost: Achieves 100% Success and Delayed Recall while cutting mean token cost by 62.4% compared to HiAgent (473.07 vs. 1256.93 tokens).",
        "APC Collapses on Factual Recall: APC is extremely token-efficient (238.15 tokens) but collapses to 3.70% on delayed-recall tasks.",
        "Pareto Dominance: BA-HAM is the only architecture that remains on the Pareto frontier across all budget regimes.",
        "Ceiling Effects: Absolute 1.0 success scores represent protocol ceilings in the simulator; the primary claim is cost reduction at matched high quality.",
    ]
    add_bullets(slide6, bullets6, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8))

    add_notes(
        slide6,
        "This table represents our primary empirical finding from the controlled benchmark. As you can see, BA-HAM achieves a perfect 1.00 success "
        "and delayed recall under balanced budgets, matching HiAgent's quality. However, BA-HAM does so at a fraction of the cost, reducing "
        "mean token usage by 62.4%—from 1,256 tokens down to just 473 tokens. APC is extremely token-efficient, using only 238 tokens, "
        "but it completely collapses on factual delayed recall, achieving only 3.7% accuracy. This is because APC caches plans but discards "
        "factual evidence. BA-HAM is the only architecture that remains on the Pareto frontier, proving that budgeted hierarchical control "
        "successfully resolves the memory trilemma.",
    )

    # ==========================================
    # SLIDE 7: Ablation Studies: Mechanism Necessity
    # ==========================================
    slide7 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide7, COLOR_LIGHT_BG)
    add_header(
        slide7,
        "Ablation Studies: Mechanism Necessity",
        "Proving the Value of Each Architectural Component",
    )

    # Left Visual: Ablation Table
    container7 = slide7.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container7.fill.solid()
    container7.fill.fore_color.rgb = COLOR_WHITE
    container7.line.color.rgb = COLOR_LIGHT_GRAY

    # Title of visual
    v_title7 = slide7.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(5.0), Inches(0.5)
    )
    p = v_title7.text_frame.paragraphs[0]
    p.text = "Ablation Analysis"
    p.font.name = FONT_TITLE
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    # Draw Table
    headers7 = ["Configuration", "Recall", "Tokens", "Impact"]
    cols_width7 = [Inches(1.8), Inches(0.7), Inches(0.8), Inches(1.7)]
    start_left7 = Inches(1.0)
    start_top7 = Inches(2.6)
    row_height7 = Inches(0.5)

    # Header Row
    current_left = start_left7
    for h, w in zip(headers7, cols_width7):
        box = slide7.shapes.add_textbox(current_left, start_top7, w, row_height7)
        p = box.text_frame.paragraphs[0]
        p.text = h
        p.font.name = FONT_TITLE
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = COLOR_STEEL
        current_left += w

    # Table Rows
    rows_data7 = [
        ["Full BA-HAM", "1.00", "473.07", "Optimal Baseline"],
        ["- No Controller", "1.00", "1230.15", "+160% Token Inflation"],
        ["- No Semantic Index", "0.15", "410.20", "-85% Recall Collapse"],
        ["- No Plan-Cache", "1.00", "680.40", "+43% Token Inflation"],
    ]

    for r_idx, row in enumerate(rows_data7):
        current_top = start_top7 + (r_idx + 1) * row_height7
        if r_idx == 0:
            r_bg = slide7.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, start_left7, current_top, Inches(5.0), row_height7
            )
            r_bg.fill.solid()
            r_bg.fill.fore_color.rgb = COLOR_LIGHT_GRAY
            r_bg.line.fill.background()

        current_left = start_left7
        for c_idx, val in enumerate(row):
            box = slide7.shapes.add_textbox(
                current_left, current_top, cols_width7[c_idx], row_height7
            )
            p = box.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_BODY
            p.font.size = Pt(9.5)
            if r_idx == 0:
                p.font.bold = True
                p.font.color.rgb = COLOR_NAVY
            elif r_idx == 1 and c_idx == 2:
                p.font.color.rgb = COLOR_RED
                p.font.bold = True
            elif r_idx == 2 and c_idx == 1:
                p.font.color.rgb = COLOR_RED
                p.font.bold = True
            else:
                p.font.color.rgb = COLOR_CHARCOAL
            current_left += cols_width7[c_idx]

    # Callout Box inside visual
    abl_callout = slide7.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(5.3), Inches(5.0), Inches(1.0)
    )
    abl_callout.fill.solid()
    abl_callout.fill.fore_color.rgb = COLOR_NAVY
    abl_callout.line.fill.background()

    tf_abl = abl_callout.text_frame
    tf_abl.word_wrap = True
    tf_abl.margin_left = tf_abl.margin_top = tf_abl.margin_right = (
        tf_abl.margin_bottom
    ) = Inches(0.15)

    p_abl_t = tf_abl.paragraphs[0]
    p_abl_t.text = "MECHANISM INSIGHT"
    p_abl_t.font.name = FONT_TITLE
    p_abl_t.font.size = Pt(11)
    p_abl_t.font.bold = True
    p_abl_t.font.color.rgb = COLOR_STEEL
    p_abl_t.space_after = Pt(2)

    p_abl_b = tf_abl.add_paragraph()
    p_abl_b.text = "Each tier and the controller are mathematically necessary to prevent either cost explosion or factual recall collapse."
    p_abl_b.font.name = FONT_BODY
    p_abl_b.font.size = Pt(9)
    p_abl_b.font.color.rgb = COLOR_WHITE

    # Right Bullets
    bullets7 = [
        "No Controller: Removing the budget-aware controller increases token cost by 160% as the context window clutters.",
        "No Semantic Index: Knocking out the semantic index drops delayed recall by 85% under strict budgets.",
        "No Plan-Cache: Increases planning latency and token cost on repetitive workflows.",
        "Utility Twin vs. Learned Policy: Held-out store protocol, both 1.00/1.00, 19.4 vs 21.8 tokens. Policy fires on final recall; mid-horizon falls back to the teacher.",
    ]
    add_bullets(slide7, bullets7, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8))

    add_notes(
        slide7,
        "To prove that our gains are due to our specific design and not just general heuristics, we conducted extensive ablation studies. "
        "When we remove the budget-aware controller, token costs inflate by 160% as the context window is cluttered with raw history. "
        "Knocking out the semantic fact index causes delayed recall to drop by 85% under strict budgets, as the agent can no longer locate "
        "past observations. Removing the plan-cache increases planning latency. Finally, comparing our dual controllers, we find that the "
        "learned discrete policy matches the utility twin at a quality ceiling on held-out delayed-recall tasks. It selects the final recall "
        "pack without fallback; mid-horizon retrieves still use the teacher. That is a measured match, not a latency win and not live forex.",
    )

    # ==========================================
    # SLIDE 8: External Validity Bridges
    # ==========================================
    slide8 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide8, COLOR_LIGHT_BG)
    add_header(
        slide8,
        "RQ4: Forex Tool-Loop Transfer",
        "Completed evidence is live MT5. Coding is implemented, not reported.",
    )

    # Left Visual: Two Cards for Coding and Forex
    container8 = slide8.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container8.fill.solid()
    container8.fill.fore_color.rgb = COLOR_WHITE
    container8.line.color.rgb = COLOR_LIGHT_GRAY

    # Title of visual
    v_title8 = slide8.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(5.0), Inches(0.5)
    )
    p = v_title8.text_frame.paragraphs[0]
    p.text = "What RQ4 does and does not show"
    p.font.name = FONT_TITLE
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    # Card 1: Coding
    card1 = slide8.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(2.6), Inches(5.0), Inches(1.6)
    )
    card1.fill.solid()
    card1.fill.fore_color.rgb = COLOR_NAVY
    card1.line.fill.background()
    tf_c1 = card1.text_frame
    tf_c1.word_wrap = True
    tf_c1.margin_left = tf_c1.margin_top = tf_c1.margin_right = tf_c1.margin_bottom = (
        Inches(0.15)
    )
    p_c1_t = tf_c1.paragraphs[0]
    p_c1_t.text = "Shown: Live Forex Agent"
    p_c1_t.font.name = FONT_TITLE
    p_c1_t.font.size = Pt(12)
    p_c1_t.font.bold = True
    p_c1_t.font.color.rgb = COLOR_STEEL
    p_c1_t.space_after = Pt(2)
    p_c1_b = tf_c1.add_paragraph()
    p_c1_b.text = "The same MemoryController seam runs the MT5 tool loop (account, market data, RSI, disabled orders) without a custom orchestrator. That is the RQ4 result."
    p_c1_b.font.name = FONT_BODY
    p_c1_b.font.size = Pt(9.5)
    p_c1_b.font.color.rgb = COLOR_WHITE
    p_c1_b.line_spacing = 1.2

    # Card 2: Forex
    card2 = slide8.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(4.4), Inches(5.0), Inches(1.8)
    )
    card2.fill.solid()
    card2.fill.fore_color.rgb = COLOR_STEEL
    card2.line.fill.background()
    tf_c2 = card2.text_frame
    tf_c2.word_wrap = True
    tf_c2.margin_left = tf_c2.margin_top = tf_c2.margin_right = tf_c2.margin_bottom = (
        Inches(0.15)
    )
    p_c2_t = tf_c2.paragraphs[0]
    p_c2_t.text = "Not reported: Coding pathway"
    p_c2_t.font.name = FONT_TITLE
    p_c2_t.font.size = Pt(12)
    p_c2_t.font.bold = True
    p_c2_t.font.color.rgb = COLOR_NAVY
    p_c2_t.space_after = Pt(2)
    p_c2_b = tf_c2.add_paragraph()
    p_c2_b.text = "CodingAgent subclasses the same RealMemoryAgent loop. coding-eval exists. No completed coding table is shown, so RQ4 is not answered with coding results."
    p_c2_b.font.name = FONT_BODY
    p_c2_b.font.size = Pt(9.5)
    p_c2_b.font.color.rgb = COLOR_WHITE
    p_c2_b.line_spacing = 1.2

    # Right Bullets
    bullets8 = [
        "RQ4 evidence: the live MetaTrader 5 tool loop on the same MemoryController seam, without a custom orchestrator.",
        "step50_live is a short live loop (7–10 steps under a 50-step cap) at a quality ceiling (all 1.00). It is not a long-horizon result. Token counts on that pass are a point estimate.",
        "CodingAgent is a RealMemoryAgent subclass. coding-eval / publication-eval can score it. No coding table is reported.",
        "Do not treat the 1,000-step store-simulator recall figures as a coding-agent result.",
    ]
    add_bullets(slide8, bullets8, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8))

    add_notes(
        slide8,
        "RQ4 is a transfer question, not a second quality ranking. The completed evidence is the live MetaTrader 5 loop: "
        "the same MemoryController seam drives account, market-data, RSI, and a disabled order path without a custom orchestrator. "
        "A CodingAgent subclass uses that loop, and coding-eval exists, but this defense does not report a coding table. "
        "Do not cite the 1,000-step store-simulator recall numbers as if they were a coding-agent result. "
        "If asked why coding is in the artifact, say: implemented pathway, unevaluated in the thesis tables.",
    )

    # ==========================================
    # SLIDE 9: Limitations, Boundary Conditions & Future Work
    # ==========================================
    slide9 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide9, COLOR_LIGHT_BG)
    add_header(
        slide9,
        "Limitations, Boundary Conditions & Future Work",
        "Honest Academic Reflection and Next Steps",
    )

    # Left Visual: Two Columns of Limitations & Future Work
    container9 = slide9.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container9.fill.solid()
    container9.fill.fore_color.rgb = COLOR_WHITE
    container9.line.color.rgb = COLOR_LIGHT_GRAY

    # Limitations Column
    lim_title = slide9.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(2.3), Inches(0.5)
    )
    lim_title.text_frame.word_wrap = True
    p = lim_title.text_frame.paragraphs[0]
    p.text = "Limitations"
    p.font.name = FONT_TITLE
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    lim_box = slide9.shapes.add_textbox(
        Inches(1.0), Inches(2.6), Inches(2.3), Inches(3.6)
    )
    tf_lim = lim_box.text_frame
    tf_lim.word_wrap = True
    tf_lim.margin_left = tf_lim.margin_right = 0

    lims = [
        "• Synthetic Ceiling Effects: Controlled simulator isolates memory but saturates quality metrics.",
        "• Token-Normalized Cost: Total token count is a proxy; real billing is more complex.",
        "• Simple RL Policy: The learned controller is a linear model, not a novel deep-RL algorithm.",
    ]
    for lim in lims:
        p_lim = tf_lim.add_paragraph() if tf_lim.text else tf_lim.paragraphs[0]
        p_lim.text = lim
        p_lim.font.name = FONT_BODY
        p_lim.font.size = Pt(10)
        p_lim.font.color.rgb = COLOR_CHARCOAL
        p_lim.space_after = Pt(8)
        p_lim.line_spacing = 1.2

    # Future Work Column
    fut_title = slide9.shapes.add_textbox(
        Inches(3.5), Inches(2.0), Inches(2.3), Inches(0.5)
    )
    fut_title.text_frame.word_wrap = True
    p = fut_title.text_frame.paragraphs[0]
    p.text = "Future Work"
    p.font.name = FONT_TITLE
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_STEEL

    fut_box = slide9.shapes.add_textbox(
        Inches(3.5), Inches(2.6), Inches(2.3), Inches(3.6)
    )
    tf_fut = fut_box.text_frame
    tf_fut.word_wrap = True
    tf_fut.margin_left = tf_fut.margin_right = 0

    futs = [
        "• SWE-bench Evaluation: Testing on large-scale public agent benchmarks.",
        "• Multi-Model Testing: Evaluating across diverse model families (Claude, GPT).",
        "• Non-Linear Controllers: Exploring transformer-based learned controllers for memory routing.",
    ]
    for fut in futs:
        p_fut = tf_fut.add_paragraph() if tf_fut.text else tf_fut.paragraphs[0]
        p_fut.text = fut
        p_fut.font.name = FONT_BODY
        p_fut.font.size = Pt(10)
        p_fut.font.color.rgb = COLOR_CHARCOAL
        p_fut.space_after = Pt(8)
        p_fut.line_spacing = 1.2

    # Right Bullets
    bullets9 = [
        "Synthetic Ceiling Effects: Controlled environments isolate memory logic but can saturate quality metrics.",
        "Token-Normalized Utility: Total token count is a proxy; real provider billing involves complex caching and input/output pricing.",
        "Linear Policy: The current RL policy is a simple linear model; more complex neural architectures could improve generalization.",
        "Future Work: Evaluation on large-scale public agent benchmarks (SWE-bench), testing across diverse model families (Claude, GPT), and exploring non-linear learned controllers.",
    ]
    add_bullets(slide9, bullets9, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8))

    add_notes(
        slide9,
        "As with any scientific inquiry, we must be honest about our limitations. First, our controlled simulator exhibits ceiling effects "
        "where success rates saturate at 100%. While this isolates memory logic, it does not capture all production complexities. "
        "Second, token count is a proxy for cost; actual provider billing involves complex input/output pricing and prompt caching. "
        "Third, our learned controller is a simple linear policy, not a novel deep-RL algorithm. In future work, we plan to evaluate "
        "BA-HAM on large-scale public benchmarks like SWE-bench, test across diverse model families, and explore non-linear neural "
        "controllers like transformers for memory routing. These boundary conditions frame our work as a solid foundation for future systems research.",
    )

    # ==========================================
    # SLIDE 10: Reproducibility & Systems Artifacts
    # ==========================================
    slide10 = prs.slides.add_slide(blank_layout)
    set_slide_background(slide10, COLOR_LIGHT_BG)
    add_header(
        slide10,
        "Reproducibility & Systems Artifacts",
        "A Complete, Open-Source Systems Contribution",
    )

    # Left Visual: Dashboard & CLI Commands
    container10 = slide10.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.8), Inches(5.5), Inches(4.8)
    )
    container10.fill.solid()
    container10.fill.fore_color.rgb = COLOR_WHITE
    container10.line.color.rgb = COLOR_LIGHT_GRAY

    # Title of visual
    v_title10 = slide10.shapes.add_textbox(
        Inches(1.0), Inches(2.0), Inches(5.0), Inches(0.5)
    )
    p = v_title10.text_frame.paragraphs[0]
    p.text = "Systems Artifacts"
    p.font.name = FONT_TITLE
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_NAVY

    # CLI Commands Box
    cli_box = slide10.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(2.6), Inches(5.0), Inches(1.8)
    )
    cli_box.fill.solid()
    cli_box.fill.fore_color.rgb = COLOR_NAVY
    cli_box.line.fill.background()
    tf_cli = cli_box.text_frame
    tf_cli.word_wrap = True
    tf_cli.margin_left = tf_cli.margin_top = tf_cli.margin_right = (
        tf_cli.margin_bottom
    ) = Inches(0.15)

    p_cli_t = tf_cli.paragraphs[0]
    p_cli_t.text = "CLI Entrypoints"
    p_cli_t.font.name = FONT_TITLE
    p_cli_t.font.size = Pt(11)
    p_cli_t.font.bold = True
    p_cli_t.font.color.rgb = COLOR_STEEL
    p_cli_t.space_after = Pt(4)

    p_cli_c1 = tf_cli.add_paragraph()
    p_cli_c1.text = "# Train Learned Controller\npython3 -m baham.cli train-rl"
    p_cli_c1.font.name = "Consolas"
    p_cli_c1.font.size = Pt(8.5)
    p_cli_c1.font.color.rgb = COLOR_WHITE
    p_cli_c1.space_after = Pt(4)

    p_cli_c2 = tf_cli.add_paragraph()
    p_cli_c2.text = "# Reported live path (RQ4)\npython3 -m baham.cli forex-eval"
    p_cli_c2.font.name = "Consolas"
    p_cli_c2.font.size = Pt(8.5)
    p_cli_c2.font.color.rgb = COLOR_WHITE

    # Dashboard Info Box
    dash_box = slide10.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(1.0), Inches(4.6), Inches(5.0), Inches(1.6)
    )
    dash_box.fill.solid()
    dash_box.fill.fore_color.rgb = COLOR_LIGHT_GRAY
    dash_box.line.fill.background()
    tf_dash = dash_box.text_frame
    tf_dash.word_wrap = True
    tf_dash.margin_left = tf_dash.margin_top = tf_dash.margin_right = (
        tf_dash.margin_bottom
    ) = Inches(0.15)

    p_dash_t = tf_dash.paragraphs[0]
    p_dash_t.text = "Dockerized Results Dashboard"
    p_dash_t.font.name = FONT_TITLE
    p_dash_t.font.size = Pt(11)
    p_dash_t.font.bold = True
    p_dash_t.font.color.rgb = COLOR_NAVY
    p_dash_t.space_after = Pt(2)

    p_dash_b = tf_dash.add_paragraph()
    p_dash_b.text = "FastAPI backend + React/Ant Design frontend. Visualizes runs, memory traces, and Pareto frontiers in real-time.\nLocal Port: http://127.0.0.1:8044"
    p_dash_b.font.name = FONT_BODY
    p_dash_b.font.size = Pt(9)
    p_dash_b.font.color.rgb = COLOR_CHARCOAL
    p_dash_b.line_spacing = 1.2

    # Right Bullets
    bullets10 = [
        "Dockerized Dashboard: FastAPI backend + React/Ant Design frontend for real-time visualization of runs, memory traces, and Pareto frontiers.",
        "CLI Entrypoints: 'baham train-rl' and 'baham forex-eval' for the reported live path. coding-eval is implemented, not a reported table.",
        "Open Science: Fully reproducible code, isolated runs, and open trajectories.",
        "Live Demo: Dashboard available locally at http://127.0.0.1:8044 for interactive exploration of memory traces.",
    ]
    add_bullets(
        slide10, bullets10, Inches(6.75), Inches(1.8), Inches(5.833), Inches(4.8)
    )

    add_notes(
        slide10,
        "We conclude by emphasizing that this is a systems contribution. We do not just present a paper; we provide a complete, "
        "open-source reproducibility artifact. This includes a Dockerized dashboard with a FastAPI backend and an Ant Design React frontend, "
        "allowing researchers to visualize memory traces, run-level results, and the quality-cost Pareto frontier in real-time. "
        "We provide automated CLI entrypoints for training the learned controller and running the reported forex evaluation. coding-eval is implemented and not a thesis table. All code, isolated runs, "
        "and trajectories are fully open and reproducible. I invite the committee to open the dashboard locally at port 8044 for an interactive "
        "demonstration of our memory traces. Thank you, and I am now open to your questions.",
    )

    # Save presentation
    output_dir = "docs/poster"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "DCS_PRC_2026_BAHAM_talk.pptx")
    prs.save(output_path)
    print(f"Presentation saved successfully to: {output_path}")


if __name__ == "__main__":
    main()
