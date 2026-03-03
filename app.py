import streamlit as st

from nlp_pipeline import analyze_text, simplify_with_transformer
from utils import get_base64_font, get_syllable_breakdown


def apply_accessibility_settings() -> None:
    """Render sidebar controls and apply global accessibility styles."""
    st.sidebar.header("🎨 Accessibility Settings")
    use_opendyslexic = st.sidebar.toggle("Use OpenDyslexic Font")

    # Load and inject OpenDyslexic font if enabled
    if use_opendyslexic:
        font_base64 = get_base64_font("OpenDyslexic-Regular.otf")
        st.markdown(
            f"""
            <style>
            @font-face {{
                font-family: 'OpenDyslexicLocal';
                src: url(data:font/opentype;base64,{font_base64}) format('opentype');
            }}

            * {{
                font-family: 'OpenDyslexicLocal', sans-serif !important;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )


def render_app() -> None:
    """Main Streamlit app layout."""
    st.set_page_config(
        page_title="NLP Reading Assistant", page_icon="📖", layout="wide"
    )

    apply_accessibility_settings()

    st.sidebar.header("⚙️ Simplification")
    strength = st.sidebar.radio(
        "Strength",
        options=["Light (1 pass)", "Strong (2 passes)"],
        index=1,
        help="Strong runs the model twice for more simplification.",
    )
    passes = 2 if "Strong" in strength else 1

    st.title("📖 NLP-Based Reading Assistant")
    text = st.text_area("Enter your text below:", height=200)

    if st.button("Simplify with AI") and text:
        try:
            with st.spinner("Simplifying with transformer model… (first run may download the model)"):
                simplified = simplify_with_transformer(text, passes=passes)
        except Exception as e:
            st.error(f"Simplification failed: {e}")
            st.stop()

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📄 Original")
            st.text_area("", value=text, height=300, disabled=True, label_visibility="collapsed")
        with col2:
            st.subheader("✨ Simplified")
            st.text_area("", value=simplified, height=300, disabled=True, label_visibility="collapsed")

        if simplified.strip() == text.strip():
            st.info("No changes were made. The model often keeps text the same when it’s already simple or very short. Try a longer sentence with harder words (e.g. *The ramifications of this convoluted explanation were incomprehensible*).")

        # Optional: list complex words in the original (informational)
        difficult_words, _ = analyze_text(text)
        if difficult_words:
            with st.expander("🔍 Complex words in original (for reference)"):
                for word in sorted(difficult_words, key=str.lower):
                    st.write(f"• **{word}** — syllables: `{get_syllable_breakdown(word)}`")


if __name__ == "__main__":
    render_app()