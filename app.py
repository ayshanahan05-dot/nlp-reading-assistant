import streamlit as st

from nlp_pipeline import analyze_text
from utils import get_syllable_breakdown, get_base64_font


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

    st.title("📖 NLP-Based Reading Assistant")
    text = st.text_area("Enter your text below:", height=200)

    if st.button("Analyze & Simplify") and text:
        # 1. Get Analysis
        difficult_words, suggestions_dict = analyze_text(text)

        # 2. Layout
        col1, col2 = st.columns([1, 2])

        with col1:
            st.subheader("🔍 Difficult Words")
            for word in difficult_words:
                suggestion = (
                    f" ➡️ **{suggestions_dict[word][0]}**"
                    if word in suggestions_dict and suggestions_dict[word]
                    else ""
                )
                st.write(
                    f"🔹 **{word}**{suggestion} (`{get_syllable_breakdown(word)}`)"
                )

        with col2:
            st.subheader("✨ Simplified & Accessible Text")

            # Build highlighted paragraph
            display_text = text
            for word, suggestions in suggestions_dict.items():
                display_text = display_text.replace(
                    word,
                    "<mark style='background-color: #fde047; padding: 0 4px; border-radius: 4px;'>"
                    f"{suggestions[0]}"
                    "</mark>",
                )

            st.markdown(f"--- \n {display_text}", unsafe_allow_html=True)
            st.info(
                "💡 Tip: The highlighted words are the contextually simpler alternatives."
            )


if __name__ == "__main__":
    render_app()