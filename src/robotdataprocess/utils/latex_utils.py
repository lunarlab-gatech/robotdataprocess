def escape_latex(text: str) -> str:
    """Escapes characters with special meaning in LaTeX (e.g. ``&``, a table column separator) so ``text`` typesets literally."""
    replacements = {
        '\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$',
        '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
        '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
    }
    return ''.join(replacements.get(ch, ch) for ch in text)
