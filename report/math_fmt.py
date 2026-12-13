# -*- coding: utf-8 -*-
"""LaTeX-grade inline & display math HTML renderer for Markdown reports.

Distinguishes:
  1. Mathematical expressions -> <span class="math">...</span> with italic variables,
     upright operators/subscripts, proper <sub>/<sup>, CSS overbars, and Unicode math glyphs.
  2. Real code / file paths / CLI flags / hyperparameter names -> <code>...</code>
  3. Prose numbers, percentages, metrics, model & dataset names -> <span class="tok">...</span>
     (renders in body serif font for SIGIR conference style, or subtle inline style in standard report).
"""
import html
import re

# Tokens that are ALWAYS code / CLI / filenames / hyperparams (never math)
CODE_PATTERNS = [
    re.compile(r'^--'),                           # CLI flags: --decouple_dec, --share_pnn 1
    re.compile(r'\.py$'),                         # filenames: GFormer.py, SimGCL.py
    re.compile(r'^src/'),                         # paths
    re.compile(r'^(emb_size|n_layers|ssl_reg|keep_rate|mae_weight|cl_rate|gamma|max_norm|early_stop|seed|rat_infer)\b'),
    re.compile(r'^Adam\s*\('),
    re.compile(r'^(PNNLayer|GTLayer|GeneralModel)'),
    re.compile(r'^Unshared PNN'),
]

# Tokens that are ALWAYS model / dataset / metric / plain numeric tokens (NOT math)
PROSE_PATTERNS = [
    re.compile(r'^(GFormer|GFormer-DA|GFormerNoSSL|LightGCN|SimGCL|DirectAU|BUIR|BPRMF)$'),
    re.compile(r'^(Grocery|Grocery_and_Gourmet_Food|Grocery_noise[\d/]+|Grocery_sp[\d/]+|ML_1M|ML_1MTOPK|lastfm|sp80)$'),
    re.compile(r'^(HR@20|NDCG@20|PNN|GT|TE|RM|Cosine-SSM|PNN\s*[+/]\s*GT)$'),
    re.compile(r'^(w/o\s+SSL|w/o\s+Uniform-CL|-TE|RM\s*\(|\+仅对称|\[请填写)'),
    re.compile(r'^HR@20'),                        # HR@20=... / NDCG@20=...
    re.compile(r'^[+-]?\.?\d[\d.,~±/%→\s]*$'),    # pure numbers, ranges, percentages, .0591 → .0554
    re.compile(r'^[\d.]+\s+vs\s+[\d.]+$'),        # 1.0155 vs 0.9367
]

# Tokens that are DEFINITELY mathematical expressions
MATH_HINT = re.compile(
    r'[α-ωΑ-ΩλρτωεΘΣ‖⊙≤≥√ᵀ→]|'
    r'_bar|_tilde|\^\{|\^[\(\w]|_\{|'
    r'\b(G_R|G_C|G_M|G_dec|E_enc|E_dec|E_train|E_test|GT_dec|L_Rec|L_MAE|L_RD|L_CIR|V_A|v_k|v_a|e_k|z_k|s_i|s_j|N_u|N_i|W_Q|W_K)\b|'
    r'^(G=\(V,\s*E\)|H=4|L|t|ln\(d\)|logsumexp\(|exp\(|1/\()|'
    r'^(p|t)=[\d.eE\-+]+$|'
    r'p=0\.\d+|'
    r'^-L_RD\b'
)

# Multi-letter math identifiers/functions that must remain UPRIGHT (Roman) inside math
UPRIGHT_WORDS = {
    'log', 'ln', 'exp', 'cos', 'sin', 'clip', 'logsumexp', 'dim',
    'TE', 'GT', 'PNN', 'enc', 'dec', 'train', 'test',
    'Rec', 'MAE', 'RD', 'CIR', 'mae', 'cl', 'b2', 'vs',
}

# Single-letter variables inside subscripts/superscripts that are Roman (labels like R, C, M, A, Q, K)
UPRIGHT_SUB_LABELS = {'R', 'C', 'M', 'A', 'Q', 'K'}


def classify_token(tok: str) -> str:
    """Return 'code', 'prose', or 'math'."""
    t = tok.strip()
    for pat in CODE_PATTERNS:
        if pat.search(t):
            return 'code'
    for pat in PROSE_PATTERNS:
        if pat.search(t):
            return 'prose'
    if MATH_HINT.search(t):
        return 'math'
    return 'prose'


def _style_script(content: str) -> str:
    """Style subscript/superscript inner text: upright known labels/words/digits, italic math vars."""
    # Replace ASCII minus with proper Unicode minus
    content = content.replace('-', '−')
    # Handle nested simple subscripts inside braced scripts (e.g., v_a ∈ V_A in Eq. 1)
    content = re.sub(
        r'([A-Za-z])_([A-Za-z0-9])',
        lambda m: '<i>%s</i><sub class="sub2">%s</sub>' % (
            m.group(1),
            ('<span class="rm">%s</span>' % m.group(2)) if m.group(2) in UPRIGHT_SUB_LABELS else ('<i>%s</i>' % m.group(2)),
        ),
        content,
    )
    # Protect already-generated HTML tags before tokenizing remaining math vars
    tags = []

    def stash(m):
        tags.append(m.group(0))
        return '\u0005%d\u0006' % (len(tags) - 1)

    content = re.sub(r'<[^>]+>', stash, content)
    tokens = re.findall(r'\u0005\d+\u0006|[A-Za-z]+|[α-ωΑ-Ω]+|[^A-Za-zα-ωΑ-Ω\u0005\u0006]+', content)
    out = []
    for tok in tokens:
        if tok.startswith('\u0005'):
            out.append(tok)
        elif tok in UPRIGHT_WORDS or tok in UPRIGHT_SUB_LABELS:
            out.append('<span class="rm">%s</span>' % tok)
        elif re.fullmatch(r'[A-Za-z]', tok):
            out.append('<i>%s</i>' % tok)
        elif re.fullmatch(r'[α-ω]', tok):
            out.append('<i>%s</i>' % tok)
        else:
            out.append(tok)
    res = ''.join(out)
    for idx, t in enumerate(tags):
        res = res.replace('\u0005%d\u0006' % idx, t)
    return res


def render_math_html(expr: str) -> str:
    """Convert ASCII/Unicode math expression into crisp LaTeX-style HTML."""
    s = expr.strip()

    # Special case: "-L_RD (b2=0)" -> keep "(b2=0)" neat
    if s == '-L_RD (b2=0)':
        return '−<i>L</i><sub><span class="rm">RD</span></sub> (<span class="rm">b2</span>=0)'

    # Special case: "+0.0230, p=0.0009" (metric delta + p-value)
    m_delta_p = re.fullmatch(r'([+-]?\d*\.?\d+),\s*p=(\d*\.?\d+(?:e[+-]?\d+)?)', s)
    if m_delta_p:
        return '%s, <i>p</i>=%s' % (m_delta_p.group(1), m_delta_p.group(2).replace('-', '−'))

    # Scientific notation p=5.68e-70 -> p = 5.68×10^{-70}
    m_sci = re.fullmatch(r'([pt])=([\d.]+)e([+-]?\d+)', s)
    if m_sci:
        exp_str = m_sci.group(3).replace('-', '−')
        return '<i>%s</i>=%s×10<sup>%s</sup>' % (m_sci.group(1), m_sci.group(2), exp_str)

    # Simple p=0.0004 or t=29.99
    m_pt = re.fullmatch(r'([pt])=([\d.]+)', s)
    if m_pt:
        return '<i>%s</i>=%s' % (m_pt.group(1), m_pt.group(2))

    # Escape HTML first
    s = html.escape(s, quote=False)

    # Stash already-styled HTML fragments (sub/sup/overbar/tilde) as they are created
    # so later variable italicization NEVER touches nested tags inside scripts.
    stashed = []

    def stash_html(fragment: str) -> str:
        stashed.append(fragment)
        return '\u0003%d\u0004' % (len(stashed) - 1)

    # Normalize Unicode math symbols
    s = s.replace('&gt;&gt;', ' ≫ ')
    s = s.replace('&lt;=', ' ≤ ')
    s = s.replace('&gt;=', ' ≥ ')
    s = s.replace('Σ', '∑')
    s = s.replace('ᵀ', stash_html('<sup>⊤</sup>'))
    s = s.replace('²', stash_html('<sup>2</sup>'))
    s = s.replace('₁', stash_html('<sub>1</sub>'))
    s = s.replace('₂', stash_html('<sub>2</sub>'))
    s = s.replace('₃', stash_html('<sub>3</sub>'))
    s = s.replace('Vₐ', 'V_A')
    s = s.replace('vₐ', 'v_a')
    s = s.replace('ₐ', stash_html('<sub><i>a</i></sub>'))

    # Handle accented bases BEFORE subscript/superscript parsing:
    s = re.sub(r'\b([HSh])_bar\b', lambda m: stash_html('<span class="ov"><i>%s</i></span>' % m.group(1)), s)
    s = re.sub(r'([HSh])_bar(?=[\^_])', lambda m: stash_html('<span class="ov"><i>%s</i></span>' % m.group(1)), s)
    s = s.replace('α_bar', stash_html('<span class="ov"><i>α</i></span>'))
    s = s.replace('α_tilde', stash_html('<i>α\u0303</i>'))
    s = s.replace('h̃', stash_html('<i>h\u0303</i>'))

    # Convert parenthesized superscripts like E^(0), E^(1)_enc, E^(2)_enc
    s = re.sub(r'\^\(([^)]+)\)', lambda m: stash_html('<sup>(%s)</sup>' % _style_script(m.group(1))), s)

    # Convert braced subscripts and superscripts: _{...}, ^{...}
    s = re.sub(r'_\{([^}]+)\}', lambda m: stash_html('<sub>%s</sub>' % _style_script(m.group(1))), s)
    s = re.sub(r'\^\{([^}]+)\}', lambda m: stash_html('<sup>%s</sup>' % _style_script(m.group(1))), s)

    # Convert unbraced subscripts/superscripts: E_enc, L_Rec, Θ_TE, λ_mae, G_R, e_k, z_k, etc.
    s = re.sub(
        r'_([A-Za-z0-9α-ωΑ-Ω]+)',
        lambda m: stash_html('<sub>%s</sub>' % _style_script(m.group(1))),
        s,
    )
    s = re.sub(
        r'\^([A-Za-z0-9\-\+∗]+)',
        lambda m: stash_html('<sup>%s</sup>' % _style_script(m.group(1))),
        s,
    )

    # Replace ASCII minus (binary or unary, e.g., -log, -clip, dim=-1) with true Unicode minus
    s = s.replace('-', '−')

    # Italicize standalone single Latin letters and lowercase Greek letters (not part of upright words)
    def style_word(m):
        w = m.group(0)
        if w in UPRIGHT_WORDS:
            return '<span class="rm">%s</span>' % w
        if len(w) == 1 and re.fullmatch(r'[A-Za-zα-ω]', w):
            return '<i>%s</i>' % w
        return w

    s = re.sub(r'[A-Za-z]+|[α-ω]', style_word, s)

    # Restore all stashed HTML fragments
    for idx, val in enumerate(stashed):
        s = s.replace('\u0003%d\u0004' % idx, val)

    # Tidy spacing around binary operators when cramped (avoid double spaces)
    s = re.sub(r'\s{2,}', ' ', s)
    return s


def render_prose_token(tok: str) -> str:
    """Format numbers/metrics/datasets nicely in serif body font, allowing safe breaks after '/'."""
    esc = html.escape(tok, quote=False)
    esc = esc.replace('-', '−') if re.fullmatch(r'-[\d.]+%?(?:~-[\d.]+%?)?', tok) else esc
    # Allow clean line wrap after '/' in long strings like Grocery_noise10/20/30
    if len(tok) >= 14 and '/' in esc:
        esc = esc.replace('/', '/<wbr>')
    return '<span class="tok">%s</span>' % esc
