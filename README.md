# Automated Interview Question Generator

A powerful Streamlit application that uses Natural Language Processing (NLP) to generate custom interview questions from job descriptions or predefined topics for this demo.

## Features

- **Multiple Input Methods**: Upload job descriptions (PDF, DOCX, TXT), paste text manually, or select from predefined domains
- **Advanced NLP Processing**: Uses spaCy for NER and KeyBERT for keyword extraction
- **Hybrid Question Generation**: Combines template-based and ML-based generation using Hugging Face models
- **Question Types**: Generates Technical, Behavioral, and Situational questions
- **Difficulty Levels**: Support for Easy, Medium, and Hard difficulty levels
- **Export Options**: Download questions as PDF or CSV files
- **Interactive UI**: Clean, responsive Streamlit interface with collapsible sections

## Installation

1. **Clone or download the project**:
   ```bash
   git clone <repository-url>
   cd Interview_Question_Generator
   ```

2. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download spaCy language model**:
   ```bash
   python -m spacy download en_core_web_sm
   ```

## Usage

1. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** to the provided URL (usually `http://localhost:8501`)

3. **Configure your input**:
   - Choose input method (Upload file, Paste text, Select domain, or Use sample)
   - Set number of questions (5-50)
   - Select difficulty level (Easy, Medium, Hard)

4. **Generate questions** by clicking the "Generate Questions" button

5. **Export results** using the download buttons for PDF or CSV formats

## Project Structure

```
Interview_Question_Generator/
│── app.py                 # Main Streamlit application
│── requirements.txt       # Python dependencies
│── README.md             # This file
│── utils/
│   ├── __init__.py       # Package initialization
│   ├── preprocess.py     # Text preprocessing and NLP utilities
│   ├── qgen.py           # Question generation logic
│   └── export.py         # Export utilities (PDF/CSV)
│── data/
│   └── sample_jd.txt     # Sample job description
```

## Components

### Preprocessing (utils/preprocess.py)
- Text cleaning and normalization
- Keyword extraction using KeyBERT
- Named Entity Recognition with spaCy
- Domain classification
- Skills extraction from job descriptions

### Question Generation (utils/qgen.py)
- Template-based question generation
- ML-based generation using Transformers
- Hybrid approach combining both methods
- Difficulty-aware question customization
- Domain-specific question templates

### Export (utils/export.py)
- PDF generation with professional formatting
- CSV export for data analysis
- Question organization by type and difficulty
- Statistics generation

## Supported File Types

- **PDF**: Uses pdfplumber for text extraction
- **DOCX**: Uses python-docx library
- **TXT**: Plain text files

## Supported Domains

- Data Science
- Software Engineering
- Marketing
- Human Resources
- General/Business

## Technical Requirements

- Python 3.8+
- 4GB+ RAM recommended for ML models
- Internet connection for model downloads

## Troubleshooting

### Common Issues

1. **spaCy model not found**: Run `python -m spacy download en_core_web_sm`
2. **CUDA/GPU errors**: The app will automatically fall back to CPU processing
3. **Memory issues**: Reduce the number of questions or restart the app
4. **File upload errors**: Ensure file format is supported and not corrupted

### Performance Issues

- Use fewer questions (10-20) for faster generation
- Close other applications to free up memory
- The first run may be slower due to model downloads

## Features in Detail

### Question Types

**Technical Questions**:
- Focus on specific skills and technologies
- Range from basic concepts to advanced implementations
- Include scenario-based technical challenges

**Behavioral Questions**:
- Situational inquiries about past experiences
- Team collaboration and leadership scenarios
- Problem-solving and decision-making examples

**Situational Questions**:
- Hypothetical work scenarios
- "What would you do if..." type questions
- Project management and conflict resolution

### Difficulty Levels

**Easy**:
- Basic concepts and definitions
- Fundamental skill demonstrations
- Simple scenario-based questions

**Medium**:
- Practical application of skills
- Real-world problem identification
- Moderate complexity scenarios

**Hard**:
- Advanced technical concepts
- Complex problem-solving scenarios
- Expert-level decision making

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this application.

## License

This project is open source and available under the MIT License.

