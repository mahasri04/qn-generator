"""
Automated Interview Question Generator
A Streamlit app for generating custom interview questions using NLP
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import sys
import os

# Add the current directory to Python path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.preprocess import TextPreprocessor, preprocess_uploaded_file
from utils.qgen import QuestionGenerator, generate_questions_for_domain
from utils.export import (
    export_to_csv, export_to_pdf, create_download_button, 
    organize_questions_by_type_and_difficulty, export_question_stats,
    validate_export_data, get_file_size
)


def main():
    """Main Streamlit application"""
    
    # Page configuration
    st.set_page_config(
        page_title="Automated Interview Question Generator",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .description {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2e8b57;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .question-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .difficulty-easy { border-left-color: #28a745; }
    .difficulty-medium { border-left-color: #ffc107; }
    .difficulty-hard { border-left-color: #dc3545; }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">Automated Interview Question Generator</h1>', unsafe_allow_html=True)
    st.markdown('<p class="description">Generate custom interview questions using NLP from job descriptions</p>', unsafe_allow_html=True)
    
    # Sidebar configuration
    with st.sidebar:
        st.markdown("## Configuration")
        
        # Input method selection
        input_method = st.radio(
            "Select input method:",
            ["Upload Job Description", "Paste Text", "Select Multiple Domains", "Use Sample"]
        )
        
        # Initialize session state
        if 'questions_generated' not in st.session_state:
            st.session_state.questions_generated = []
        if 'analysis_data' not in st.session_state:
            st.session_state.analysis_data = {}
        
        # Input handling
        input_text = ""
        domain_analysis = {}
        
        if input_method == "Upload Job Description":
            uploaded_file = st.file_uploader(
                "Choose a file (PDF, DOCX, or TXT)",
                type=['pdf', 'docx', 'txt'],
                help="Upload a job description file"
            )
            
            if uploaded_file:
                with st.spinner("Processing file..."):
                    input_text = preprocess_uploaded_file(uploaded_file)
                    if input_text:
                        st.success("File processed successfully!")
                    else:
                        st.error("Failed to extract text from file")
        
        elif input_method == "Paste Text":
            input_text = st.text_area(
                "Paste job description text:",
                height=200,
                placeholder="Enter job description text here..."
            )
        
        elif input_method == "Select Multiple Domains":
            st.markdown("**Select up to 3 domains:**")
            domain_options = [
                ("Data Science", "data_science"),
                ("Software Engineering", "software_engineering"), 
                ("Marketing", "marketing"),
                ("Human Resources", "hr"),
                ("Finance & Banking", "finance"),
                ("Healthcare", "healthcare"),
                ("Operations & Supply Chain", "operations"),
                ("Sales & Business Development", "sales"),
                ("General Business", "general")
            ]
            
            selected_domains = st.multiselect(
                "Choose domains for question generation:",
                options=[opt[1] for opt in domain_options],
                format_func=lambda x: next(opt[0] for opt in domain_options if opt[1] == x),
                default=["software_engineering"],
                max_selections=3,
                help="Select up to 3 domains to generate diverse questions"
            )
            
            if selected_domains:
                st.success(f"Selected domains: {', '.join([next(opt[0] for opt in domain_options if opt[1] == dom) for dom in selected_domains])}")
        
        elif input_method == "Use Sample":
            sample_file_path = os.path.join("data", "sample_jd.txt")
            try:
                with open(sample_file_path, 'r', encoding='utf-8') as f:
                    input_text = f.read()
                st.success("Sample job description loaded!")
            except FileNotFoundError:
                st.error("Sample file not found")
        
        # Question generation parameters
        st.markdown("## Question Parameters")
        
        num_questions = st.slider(
            "Number of questions:",
            min_value=5,
            max_value=50,
            value=15,
            step=5
        )
        
        difficulty = st.selectbox(
            "Difficulty level:",
            ["Easy", "Medium", "Hard"]
        )
        
        # Clean difficulty for processing
        difficulty_clean = difficulty.lower()
        
        # Generate button
        generate_button = st.button("Generate Questions", type="primary")
        
        # Analysis display when available
        if st.session_state.analysis_data:
            st.markdown("## Analysis Summary")
            analysis = st.session_state.analysis_data
            
            if analysis:
                st.write(f"**Domain:** {analysis.get('domain', 'N/A').replace('_', ' ').title()}")
                st.write(f"**Keywords Found:** {len(analysis.get('keywords', []))}")
                st.write(f"**Skills Identified:** {len(analysis.get('skills', []))}")
                st.write(f"**Word Count:** {analysis.get('word_count', 0)}")
                
                if analysis.get('skills'):
                    st.write("**Top Skills:**")
                    for skill in analysis.get('skills', [])[:5]:
                        st.write(f"• {skill}")
    
    # Main content area
    if generate_button:
        # Show progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Initialize components
            status_text.text("Initializing NLP models...")
            preprocessor = TextPreprocessor()
            progress_bar.progress(10)
            
            if input_method == "Select Multiple Domains":
                # Generate multi-domain questions
                status_text.text("Generating multi-domain questions...")
                progress_bar.progress(30)
                
                all_questions = []
                questions_per_domain = max(1, num_questions // len(selected_domains)) if selected_domains else num_questions
                
                for i, domain in enumerate(selected_domains):
                    status_text.text(f"Generating questions for {domain} ({i+1}/{len(selected_domains)})...")
                    domain_questions = generate_questions_for_domain(domain, questions_per_domain, difficulty_clean)
                    all_questions.extend(domain_questions)
                
                questions = all_questions[:num_questions]  # Limit to requested number
                
                # Create analysis data for display
                domain_analysis = {
                    'domain': ','.join(selected_domains),
                    'keywords': ['multi-domain', 'cross-functional'],
                    'skills': ['domain-specific skills'],
                    'word_count': 0,
                    'selected_domains': selected_domains
                }
                
            else:
                if not input_text:
                    st.error("Please provide job description text or upload a file.")
                    return
                
                # Analyze job description
                status_text.text("Analyzing job description...")
                progress_bar.progress(40)
                
                domain_analysis = preprocessor.analyze_job_description(input_text)
                
                status_text.text("Generating questions using hybrid approach...")
                progress_bar.progress(70)
                
                # Generate questions
                generator = QuestionGenerator()
                questions = generator.generate_hybrid_questions(
                    domain_analysis, num_questions, difficulty_clean
                )
            
            # Validate generated questions
            if not validate_export_data(questions):
                st.error("Generated questions failed validation. Please try again.")
                return
            
            progress_bar.progress(90)
            status_text.text("Finalizing...")
            
            # Store in session state
            st.session_state.questions_generated = questions
            st.session_state.analysis_data = domain_analysis
            
            progress_bar.progress(100)
            status_text.text("✅ Questions generated successfully!")
            
            # Clear progress after a moment
            import time
            time.sleep(1)
            progress_bar.empty()
            status_text.empty()
            
        except Exception as e:
            st.error(f"An error occurred during generation: {str(e)}")
            st.exception(e)
    
        # Display generated questions
        if st.session_state.questions_generated:
            st.markdown('<h2 class="section-header">Generated Questions</h2>', unsafe_allow_html=True)
            
            # Organize questions by type and difficulty
            organized_questions = organize_questions_by_type_and_difficulty(st.session_state.questions_generated)
            
            # Generate statistics
            stats = export_question_stats(st.session_state.questions_generated)
            
            # Display stats
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Questions", stats['total_questions'])
            with col2:
                st.metric("Question Types", len(stats['by_type']))
            with col3:
                st.metric("Difficulty Levels", len(stats['by_difficulty']))
            with col4:
                st.metric("Domains", len(stats['by_domain']))
        
            # Display questions in collapsible sections
            for category, difficulties in organized_questions.items():
                with st.expander(f"{category} Questions ({len([q for diff_list in difficulties.values() for q in diff_list])})"):
                    
                    for difficulty in ['easy', 'medium', 'hard']:
                        if difficulty in difficulties:
                            diff_questions = difficulties[difficulty]
                            difficulty_label = difficulty.title()
                            
                            if diff_questions:
                                st.markdown(f"### {difficulty_label} ({len(diff_questions)} questions) ")
                                
                                for idx, q in enumerate(diff_questions, 1):
                                    question_text = q.get('question', '')
                                    
                                    # Use st.container for better organization
                                    with st.container():
                                        # Question display using simple format that works reliably
                                        st.markdown(f"** Q{q.get('id', idx)}**: {question_text}")
                                        
                                        # Metadata in a smaller format
                                        col1, col2, col3 = st.columns(3)
                                        with col1:
                                            st.caption(f"Keyword: {q.get('keyword', 'N/A')}")
                                        with col2:
                                            st.caption(f"Domain: {q.get('domain', 'N/A').replace('_', ' ').title()}")
                                        with col3:
                                            st.caption(f"Difficulty: {difficulty.title()}")
                                        
                                        # Visual separator with hearts
                                        st.markdown("--")
        
            # Export section  
            st.markdown('<h2 class="section-header">Export Questions</h2>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                questions_df = pd.DataFrame(st.session_state.questions_generated)
                
                # CSV Export
                csv_buffer = export_to_csv(st.session_state.questions_generated, "interview_questions.csv")
                if csv_buffer:
                    csv_size = get_file_size(csv_buffer)
                    st.download_button(
                        label=f"Download CSV ({csv_size})",
                        data=csv_buffer.getvalue(),
                        file_name="interview_questions.csv",
                        mime="text/csv",
                        help="Download questions as CSV file"
                    )
            
            with col2:
                # PDF Export
                template_info = {
                    'title': 'Automated Interview Questions ',
                    'metadata': {
                        'domain': st.session_state.analysis_data.get('domain', 'N/A'),
                        'difficulty': difficulty_clean.title(),
                        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                }
                
                pdf_buffer = export_to_pdf(st.session_state.questions_generated, "interview_questions.pdf", template_info)
                if pdf_buffer:
                    pdf_size = get_file_size(pdf_buffer)
                    st.download_button(
                        label=f"Download PDF ({pdf_size})",
                        data=pdf_buffer.getvalue(),
                        file_name="interview_questions.pdf",
                        mime="application/pdf",
                        help="Download questions as PDF document"
                    )
        
            # Display keyword analysis
            if st.session_state.analysis_data and st.session_state.analysis_data.get('keywords'):
                st.markdown('<h2 class="section-header">Keyword Analysis</h2>', unsafe_allow_html=True)
                
                keywords = st.session_state.analysis_data.get('keywords', [])[:15]
                keyword_scores = st.session_state.analysis_data.get('keyword_scores', {})
                scores = [keyword_scores.get(kw, 0.0) for kw in keywords]
                
                keywords_df = pd.DataFrame({
                    'Keywords': keywords,
                    'Scores': scores
                })
                
                if not keywords_df.empty:
                    st.dataframe(keywords_df, use_container_width=True)
    
    # Footer
    st.markdown("""
    <footer style="margin-top: 1rem; padding: 1rem; background-color: #000000; border-radius: 0 normal-line-align: center;">
        <p><em>Built with Streamlit, spaCy, KeyBERT, and Transformers</em></p>
        <p><small>Automated Interview Question Generator - Powered by NLP</small></p>
    </footer>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
