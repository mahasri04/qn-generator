"""
Text preprocessing utilities for job description analysis
"""

import re
import spacy
from keybert import KeyBERT
import pandas as pd
from typing import List, Dict, Tuple


class TextPreprocessor:
    def __init__(self):
        """Initialize the text preprocessor with spaCy and KeyBERT models"""
        try:
            # Load spaCy model
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("spaCy model not found. Please run: python -m spacy download en_core_web_sm")
            self.nlp = None
        
        # Initialize KeyBERT
        self.kw_model = KeyBERT()
        
        # Domain-specific skill keywords
        self.domain_skills = {
            "data_science": [
                "python", "r", "sql", "machine learning", "statistics", "data analysis",
                "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "data visualization",
                "tableau", "powerbi", "big data", "hadoop", "spark", "AWS", "azure"
            ],
            "software_engineering": [
                "javascript", "java", "python", "react", "angular", "vue", "node.js",
                "express", "django", "flask", "spring", "sql", "mongodb", "redis",
                "docker", "kubernetes", "git", "agile", "scrum", "devops", "ci/cd"
            ],
            "marketing": [
                "seo", "sem", "google analytics", "facebook ads", "content marketing",
                "social media", "email marketing", "crm", "hubspot", "salesforce",
                "marketing automation", "ppc", "affiliate marketing", "brand management"
            ],
            "hr": [
                "recruitment", "talent acquisition", "performance management", "employee relations",
                "hrms", "workday", "bambooHR", "compensation", "benefits administration",
                "training", "onboarding", "hr analytics", "diversity", "inclusion"
            ]
        }
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize the input text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation for sentences
        text = re.sub(r'[^\w\s.,!?;:(/)\-\'"]+', ' ', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove phone numbers
        text = re.sub(r'[\+]?[1-9]?[\s]?[\(]?[0-9]{3}[\)]?[\s\-]?[0-9]{3}[\s\-]?[0-9]{4}', '', text)
        
        return text.strip()
    
    def extract_keywords_keybert(self, text: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """Extract keywords using KeyBERT"""
        try:
            cleaned_text = self.clean_text(text)
            keywords = self.kw_model.extract_keywords(
                cleaned_text, 
                keyphrase_ngram_range=(1, 3), 
                stop_words='english',
                top_k=top_k,
                use_mmr=True,
                diversity=0.5
            )
            return keywords
        except Exception as e:
            print(f"KeyBERT extraction failed: {e}")
            return []
    
    def extract_ner_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract Named Entity Recognition entities from text"""
        if not self.nlp or not text:
            return {"roles": [], "technologies": [], "skills": [], "organizations": []}
        
        doc = self.nlp(text)
        entities = {
            "roles": [],
            "technologies": [],
            "skills": [],
            "organizations": [],
            "locations": []
        }
        
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                entities["roles"].append(ent.text)
            elif ent.label_ == "ORG":
                entities["organizations"].append(ent.text)
            elif ent.label_ == "GPE":
                entities["locations"].append(ent.text)
            elif ent.label_ == "WORK_OF_ART" and any(
                tech in ent.text.lower() for tech in [
                    "python", "java", "javascript", "react", "angular", "sql", "aws", "azure"
                ]
            ):
                entities["technologies"].append(ent.text)
        
        return entities
    
    def extract_skills_from_text(self, text: str, domain: str = None) -> List[str]:
        """Extract domain-specific skills from text"""
        cleaned_text = self.clean_text(text).lower()
        found_skills = []
        
        # If domain is specified, check against domain skills
        if domain and domain.lower() in self.domain_skills:
            domain_keywords = self.domain_skills[domain.lower()]
            for skill in domain_keywords:
                if skill.lower() in cleaned_text:
                    found_skills.append(skill)
        
        # Always check for common technical terms
        common_tech_words = [
            "python", "java", "javascript", "react", "angular", "vue", "node", "express",
            "django", "flask", "spring", "mysql", "postgresql", "mongodb", "redis",
            "aws", "azure", "docker", "kubernetes", "git", "jenkins", "agile", "scrum"
        ]
        
        for tech in common_tech_words:
            if tech in cleaned_text and tech not in found_skills:
                found_skills.append(tech)
        
        return list(set(found_skills))  # Remove duplicates
    
    def classify_domain(self, text: str) -> str:
        """Classify the domain of the job description"""
        text_lower = self.clean_text(text).lower()
        
        domain_scores = {}
        for domain, skills in self.domain_skills.items():
            score = sum(1 for skill in skills if skill.lower() in text_lower)
            domain_scores[domain] = score
        
        if domain_scores:
            return max(domain_scores, key=domain_scores.get)
        return "general"
    
    def extract_requirements_section(self, text: str) -> str:
        """Extract the requirements/qualifications section from JD"""
        # Look for common section headers
        sections = [
            r"(?:requirements?|qualifications?)", 
            r"(?:skills?|competencies)", 
            r"(?:experience|background)",
            r"(?:must have|should have)"
        ]
        
        lines = text.split('\n')
        requirements_lines = []
        capturing = False
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check if this line starts a requirements section
            if any(re.search(section, line.lower()) for section in sections):
                capturing = True
                continue
            
            # Stop capturing if we hit another section or end
            if capturing and len(line.split()) > 3 and any(word in line.lower() for word in ['responibilities?', 'duties', 'salary', 'benefits', 'location']):
                break
                
            if capturing:
                requirements_lines.append(line)
        
        return '\n'.join(requirements_lines) if requirements_lines else text
    
    def analyze_job_description(self, text: str) -> Dict:
        """Comprehensive analysis of job description"""
        cleaned_text = self.clean_text(text)
        
        # Extract various components
        keywords = self.extract_keywords_keybert(cleaned_text)
        entities = self.extract_ner_entities(cleaned_text)
        domain = self.classify_domain(cleaned_text)
        skills = self.extract_skills_from_text(cleaned_text, domain)
        requirements = self.extract_requirements_section(text)
        
        analysis = {
            "cleaned_text": cleaned_text,
            "keywords": [kw[0] for kw in keywords],
            "keyword_scores": dict(keywords),
            "entities": entities,
            "domain": domain,
            "skills": skills,
            "requirements_text": requirements,
            "word_count": len(cleaned_text.split()),
            "character_count": len(cleaned_text)
        }
        
        return analysis


def preprocess_uploaded_file(file) -> str:
    """Extract text from uploaded file based on file type"""
    if file.type == "application/pdf":
        import pdfplumber
        try:
            with pdfplumber.open(file) as pdf:
                text = ""
                for page in pdf.pages:
                    text += page.extract_text() or ""
                return text
        except Exception as e:
            print(f"PDF processing error: {e}")
            return ""
    
    elif file.type in [
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword"
    ]:
        from docx import Document
        try:
            doc = Document(file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except Exception as e:
            print(f"DOCX processing error: {e}")
            return ""
    
    elif file.type == "text/plain":
        try:
            return str(file.read(), "utf-8")
        except Exception as e:
            print(f"Text file processing error: {e}")
            return ""
    
    else:
        print(f"Unsupported file type: {file.type}")
        return ""
