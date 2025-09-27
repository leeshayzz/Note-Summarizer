import streamlit as st
import nltk
from text_summarizer import TextSummarizer
from file_parser import FileParser
from keyword_analyzer import KeywordAnalyzer
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import io

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def generate_pdf(original_text, summary_text):
    """Generate PDF with original text and summary"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                          rightMargin=72, leftMargin=72,
                          topMargin=72, bottomMargin=18)
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        spaceAfter=30,
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=12,
    )
    
    story = []
    
    # Title
    story.append(Paragraph("AI Note Summarizer Report", title_style))
    story.append(Spacer(1, 12))
    
    # Summary section
    story.append(Paragraph("Summary", heading_style))
    summary_para = Paragraph(summary_text.replace('\n', '<br/>'), styles['Normal'])
    story.append(summary_para)
    story.append(Spacer(1, 20))
    
    # Original text section
    story.append(Paragraph("Original Text", heading_style))
    original_para = Paragraph(original_text.replace('\n', '<br/>'), styles['Normal'])
    story.append(original_para)
    
    doc.build(story)
    buffer.seek(0)
    return buffer

def highlight_sentences(text, important_sentences):
    """Highlight important sentences in the text"""
    highlighted_text = text
    for sentence in important_sentences:
        sentence_clean = sentence.strip()
        if sentence_clean in highlighted_text:
            highlighted_text = highlighted_text.replace(
                sentence_clean, 
                f"**{sentence_clean}**"
            )
    return highlighted_text

def main():
    st.set_page_config(
        page_title="AI Note Summarizer",
        page_icon="📝",
        layout="wide"
    )
    
    st.title("📝 AI Note Summarizer")
    st.markdown("*Upload a text file or paste your content to generate an extractive summary*")
    
    # Initialize session state
    if 'text_content' not in st.session_state:
        st.session_state.text_content = ""
    if 'summary' not in st.session_state:
        st.session_state.summary = ""
    if 'important_sentences' not in st.session_state:
        st.session_state.important_sentences = []
    if 'last_uploaded_file' not in st.session_state:
        st.session_state.last_uploaded_file = None
    if 'keyword_analysis' not in st.session_state:
        st.session_state.keyword_analysis = None
    
    # Input section
    st.header("📄 Input Text")
    
    # Create two columns for input options
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Upload Document")
        
        # Initialize file parser
        file_parser = FileParser()
        supported_formats = file_parser.get_supported_formats()
        format_descriptions = file_parser.get_format_descriptions()
        
        # Create help text with supported formats
        help_text = "Supported formats:\n" + "\n".join([f"• {ext.upper()}: {desc}" for ext, desc in format_descriptions.items()])
        
        uploaded_file = st.file_uploader(
            "Choose a document file",
            type=supported_formats,
            help=help_text
        )
        
        if uploaded_file is not None:
            # Create a unique identifier for the file to prevent reprocessing on reruns
            file_id = f"{uploaded_file.name}_{uploaded_file.size}"
            
            # Only process if this is a new file
            if st.session_state.last_uploaded_file != file_id:
                try:
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        text_content = file_parser.parse_file(uploaded_file)
                        st.session_state.text_content = text_content
                        st.session_state.last_uploaded_file = file_id
                        
                        # Clear previous analysis when new file is uploaded
                        st.session_state.summary = ""
                        st.session_state.important_sentences = []
                        st.session_state.keyword_analysis = None
                        
                        # Show file info
                        file_info = f"**{uploaded_file.name}** processed successfully!"
                        file_info += f"\n- File type: {uploaded_file.name.split('.')[-1].upper()}"
                        file_info += f"\n- Content length: {len(text_content):,} characters"
                        file_info += f"\n- Word count: ~{len(text_content.split()):,} words"
                        
                        st.success(file_info)
                        
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
                    st.info("Please ensure your file is not corrupted and contains readable text.")
            else:
                # File already processed, just show info
                if st.session_state.text_content:
                    file_info = f"**{uploaded_file.name}** (already loaded)"
                    file_info += f"\n- File type: {uploaded_file.name.split('.')[-1].upper()}"
                    file_info += f"\n- Content length: {len(st.session_state.text_content):,} characters"
                    file_info += f"\n- Word count: ~{len(st.session_state.text_content.split()):,} words"
                    
                    st.info(file_info)
    
    with col2:
        st.subheader("Paste Text")
        pasted_text = st.text_area(
            "Or paste your text here:",
            height=200,
            placeholder="Paste your text content here...",
            help="You can paste text directly instead of uploading a file"
        )
        
        if pasted_text:
            st.session_state.text_content = pasted_text
    
    # Processing section
    if st.session_state.text_content:
        st.header("⚙️ Summarization Settings")
        
        # Summary length slider
        summary_length = st.slider(
            "Summary Length",
            min_value=0.1,
            max_value=0.5,
            value=0.3,
            step=0.05,
            format="%.0f%%",
            help="Select what percentage of the original text to include in the summary"
        )
        
        # Convert to percentage for display
        summary_percentage = int(summary_length * 100)
        st.write(f"Summary will contain approximately **{summary_percentage}%** of the original text")
        
        # Generate summary button
        if st.button("🔍 Generate Summary", type="primary"):
            with st.spinner("Analyzing text and generating summary..."):
                try:
                    # Generate summary
                    summarizer = TextSummarizer()
                    summary, important_sentences = summarizer.summarize(
                        st.session_state.text_content, 
                        summary_ratio=summary_length
                    )
                    st.session_state.summary = summary
                    st.session_state.important_sentences = important_sentences
                    
                    # Perform keyword analysis
                    keyword_analyzer = KeywordAnalyzer()
                    keyword_analysis = keyword_analyzer.analyze_text(
                        st.session_state.text_content,
                        num_keywords=10,
                        num_topics=3
                    )
                    st.session_state.keyword_analysis = keyword_analysis
                    
                    st.success("Summary and keyword analysis completed successfully!")
                except Exception as e:
                    st.error(f"Error generating summary: {str(e)}")
        
        # Display results
        if st.session_state.summary:
            st.header("📊 Results")
            
            # Toggle for highlighting
            highlight_toggle = st.checkbox(
                "🖍️ Highlight important sentences in original text",
                help="Shows which sentences were selected for the summary"
            )
            
            # Create two columns for side-by-side display
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("📝 Original Text")
                if highlight_toggle:
                    highlighted_text = highlight_sentences(
                        st.session_state.text_content,
                        st.session_state.important_sentences
                    )
                    st.markdown(highlighted_text)
                else:
                    st.text_area(
                        "",
                        value=st.session_state.text_content,
                        height=400,
                        disabled=True,
                        key="original_display"
                    )
            
            with col2:
                st.subheader("✨ Generated Summary")
                st.text_area(
                    "",
                    value=st.session_state.summary,
                    height=400,
                    disabled=True,
                    key="summary_display"
                )
            
            # Statistics
            st.subheader("📈 Summary Statistics")
            original_word_count = len(st.session_state.text_content.split())
            summary_word_count = len(st.session_state.summary.split())
            compression_ratio = (summary_word_count / original_word_count) * 100 if original_word_count > 0 else 0
            
            stat_col1, stat_col2, stat_col3 = st.columns(3)
            
            with stat_col1:
                st.metric("Original Words", original_word_count)
            
            with stat_col2:
                st.metric("Summary Words", summary_word_count)
            
            with stat_col3:
                st.metric("Compression Ratio", f"{compression_ratio:.1f}%")
            
            # Keyword Analysis section
            if st.session_state.keyword_analysis:
                st.header("🔑 Keyword Analysis")
                
                # Create tabs for different analysis views
                keyword_tab, topic_tab = st.tabs(["📋 Keywords", "🎯 Topics"])
                
                with keyword_tab:
                    st.subheader("📈 Top Keywords")
                    
                    # Display combined keywords
                    keywords = st.session_state.keyword_analysis['keywords']['combined']
                    if keywords:
                        # Create keyword display in columns
                        keyword_cols = st.columns(2)
                        
                        for i, (keyword, score) in enumerate(keywords[:10]):
                            col_idx = i % 2
                            with keyword_cols[col_idx]:
                                # Display keyword with score bar
                                st.metric(
                                    label=keyword.title(),
                                    value=f"{score:.3f}",
                                    help=f"Importance score: {score:.3f}"
                                )
                    else:
                        st.info("No keywords extracted")
                    
                    # Keyword extraction method comparison
                    with st.expander("🔍 View Different Extraction Methods"):
                        method_col1, method_col2 = st.columns(2)
                        
                        with method_col1:
                            st.write("**Frequency-based Keywords:**")
                            freq_keywords = st.session_state.keyword_analysis['keywords']['frequency']
                            for keyword, freq in freq_keywords[:5]:
                                st.write(f"• {keyword} ({freq})")
                        
                        with method_col2:
                            st.write("**TF-IDF Keywords:**")
                            tfidf_keywords = st.session_state.keyword_analysis['keywords']['tfidf']
                            for keyword, score in tfidf_keywords[:5]:
                                st.write(f"• {keyword} ({score:.3f})")
                
                with topic_tab:
                    st.subheader("🎯 Topic Analysis")
                    
                    topics = st.session_state.keyword_analysis['topics']
                    if topics:
                        for topic in topics:
                            with st.expander(f"**{topic['description']}**"):
                                st.write("**Key terms:**")
                                topic_keywords = topic['keywords']
                                
                                # Display topic keywords in a nice format
                                keyword_text = " • ".join([kw[0] for kw in topic_keywords[:5]])
                                st.write(keyword_text)
                                
                                # Show detailed scores
                                st.write("**Detailed scores:**")
                                for keyword, score in topic_keywords:
                                    st.write(f"- {keyword}: {score:.4f}")
                    else:
                        st.info("No topics identified")
                
                # Text Analysis Statistics
                stats = st.session_state.keyword_analysis['statistics']
                st.subheader("📊 Text Analysis Statistics")
                
                stats_col1, stats_col2, stats_col3 = st.columns(3)
                
                with stats_col1:
                    st.metric("Total Words", stats['total_words'])
                
                with stats_col2:
                    st.metric("Unique Words", stats['unique_words'])
                
                with stats_col3:
                    if stats['total_words'] > 0:
                        uniqueness = (stats['unique_words'] / stats['total_words']) * 100
                        st.metric("Vocabulary Richness", f"{uniqueness:.1f}%")
                    else:
                        st.metric("Vocabulary Richness", "0%")
            
            # Export section
            st.header("💾 Export Options")
            
            export_col1, export_col2 = st.columns(2)
            
            with export_col1:
                # Text export
                st.download_button(
                    label="📄 Download as Text (.txt)",
                    data=st.session_state.summary,
                    file_name="summary.txt",
                    mime="text/plain",
                    help="Download the summary as a plain text file"
                )
            
            with export_col2:
                # PDF export
                try:
                    pdf_buffer = generate_pdf(st.session_state.text_content, st.session_state.summary)
                    st.download_button(
                        label="📑 Download as PDF (.pdf)",
                        data=pdf_buffer.getvalue(),
                        file_name="summary_report.pdf",
                        mime="application/pdf",
                        help="Download a formatted PDF with both original text and summary"
                    )
                except Exception as e:
                    st.error(f"Error generating PDF: {str(e)}")
    
    else:
        st.info("👆 Please upload a text file or paste some content to get started!")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666666; font-size: 14px;'>
            Built with ❤️ using Streamlit | AI Note Summarizer
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
