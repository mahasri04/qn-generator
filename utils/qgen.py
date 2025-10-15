"""
Question generation utilities using hybrid approach (template-based + ML-based)
"""

import random
import re
from typing import List, Dict, Any
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch


class QuestionGenerator:
    def __init__(self):
        """Initialize the question generator with ML models"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize models for question generation
        try:
            # Use a smaller model that's better for question generation
            model_name = "microsoft/DialoGPT-medium"
            self.qg_pipeline = pipeline(
                "text-generation",
                model=model_name,
                tokenizer=model_name,
                device=0 if torch.cuda.is_available() else -1
            )
        except Exception as e:
            print(f"Model loading failed: {e}")
            self.qg_pipeline = None
        
        # Template-based question generators
        self.technical_templates = [
            "Explain the significance of {skill} in {domain}.",
            "How would you implement {skill} in a real-world scenario?",
            "What are the best practices for {skill}?",
            "Describe your experience with {skill}.",
            "What challenges have you faced with {skill}?",
            "How do you optimize {skill} for better performance?",
            "What's the difference between {skill1} and {skill2}?",
            "When would you choose {skill} over alternatives?",
            "How do you debug issues related to {skill}?",
            "What advanced features of {skill} have you used?"
        ]
        
        self.behavioral_templates = [
            "Tell me about a time when you had to {situation}.",
            "Describe a situation where you had to {action}.",
            "Give me an example of when you had to {challenge}.",
            "Tell me about when you worked with a difficult {person_type}.",
            "Describe a time you had to {decision}.",
            "Tell me about when you had to {change}.",
            "Give an example of when you {achievement}.",
            "Describe a situation where you had to {leadership}.",
            "Tell me about when you had to {problem_solve}.",
            "Give an example of when you {innovation}."
        ]
        
        self.situational_verbes = [
            "solve a complex problem", "work under pressure", "meet a tight deadline",
            "learn a new technology", "collaborate with different teams", "optimize performance",
            "handle conflicting requirements", "manage multiple projects", "resolve team conflicts",
            "adapt to changing requirements", "mentor junior colleagues", "implement best practices"
        ]
        
        self.person_types = [
            "teammate", "stakeholder", "client", "manager", "junior developer", "designer",
            "product manager", "customer", "vendor", "cross-functional team member"
        ]
        
        self.action_mapping = {
            "technical": ["debugged a complex issue", "optimized system performance", "architected a solution", 
                        "implemented best practices", "integrated third-party APIs", "scaled an application"],
            "behavioral": ["motivated your team", "communicated with stakeholders", "resolved conflicts",
                         "delegated responsibilities", "provided constructive feedback", "facilitated meetings"],
            "leadership": ["led a cross-functional team", "inspired team members", "mentored a junior",
                         "coordinated multiple initiatives", "made difficult decisions", "created a positive culture"],
            "problem_solving": ["analyze root cause", "brainstorm solutions", "prototype quickly", 
                              "test assumptions", "iterate on feedback", "document learnings"],
            "innovation": ["pioneered a new approach", "experimented with new technologies", "improved processes",
                         "creative solution", "automated manual tasks", "introduced best practices"]
        }
    
    def generate_template_based_questions(self, domain_analysis: Dict, num_questions: int, difficulty: str) -> List[Dict]:
        """Generate questions using templates"""
        questions = []
        keywords = domain_analysis.get("keywords", [])
        skills = domain_analysis.get("skills", [])
        domain = domain_analysis.get("domain", "general")
        
        # Filter keywords and skills for quality
        quality_keywords = [kw for kw in keywords if len(kw.split()) <= 3 and len(kw) > 2]
        
        technical_questions = []
        behavioral_questions = []
        situational_questions = []
        
        # Generate Technical Questions
        for template in self.technical_templates[:num_questions//2]:
            if not skills:
                if quality_keywords:
                    selected_skill = random.choice(quality_keywords)
                else:
                    continue
            else:
                selected_skill = random.choice(skills)
            
            # Select difficulty-based phrasing
            if difficulty == "easy":
                phrase_modifiers = ["", "basic ", "fundamental "]
            elif difficulty == "hard":
                phrase_modifiers = ["advanced ", "complex ", "expert-level "]
            else:  # medium
                phrase_modifiers = ["", "intermediate ", "practical "]
            
            modifier = random.choice(phrase_modifiers)
            skill_with_modifier = f"{modifier}{selected_skill}"
            
            question_text = template.replace("{skill}", skill_with_modifier).replace("{domain}", domain.replace("_", " ").title())
            
            technical_questions.append({
                "question": question_text,
                "type": "Technical",
                "difficulty": difficulty.lower(),
                "keyword": selected_skill,
                "domain": domain
            })
        
        # Generate Behavioral Questions
        for template in self.behavioral_templates[:num_questions//3]:
            situation = random.choice(self.situational_verbes)
            person = random.choice(self.person_types)
            
            # Map to appropriate action based on domain
            if domain == "software_engineering":
                actions = random.choice(self.action_mapping.get("technical", self.action_mapping["problem_solving"]))
            elif domain in ["hr", "management"]:
                actions = random.choice(self.action_mapping.get("leadership", self.action_mapping["behavioral"]))
            else:
                actions = random.choice(self.action_mapping["problem_solving"])
            
            question_text = template.replace("{situation}", situation).replace(
                "{person_type}", person).replace("{action}", actions).replace(
                "{challenge}", situation).replace("{decision}", actions).replace(
                "{change}", actions).replace("{achievement}", actions).replace(
                "{leadership}", actions).replace("{problem_solve}", actions).replace(
                "{innovation}", actions)
            
            behavioral_questions.append({
                "question": question_text,
                "type": "Behavioral",
                "difficulty": difficulty.lower(),
                "scenario": situation,
                "domain": domain
            })
        
        # Generate Situational Questions
        scenario_templates = [
            "Imagine you are {role} and you need to {action}, how would you proceed?",
            "You're working on a project that requires {skill}. How would you ensure {outcome}?",
            "A team member approaches you with {challenge} related to {skill}. How do you respond?",
            "During a sprint, you realize {problem} with implementing {skill}. What's your approach?",
            "The client requests {requirement} but your {skill} implementation has {limitation}. How do you handle this?"
        ]
        
        roles = ["lead developer", "tech lead", "senior engineer", "data scientist", "full-stack developer", "backend engineer"]
        outcomes = ["high-quality delivery", "team productivity", "client satisfaction", "code maintainability", "performance"]
        problems = ["compatibility issues", "performance bottlenecks", "security vulnerabilities", "scalability concerns"]
        requirements = ["deeper integration", "faster processing", "real-time updates", "better security", "enhanced UX"]
        limitations = ["performance issues", "security constraints", "scalability problems", "time constraints", "budget restrictions"]
        
        for i in range(num_questions - len(technical_questions) - len(behavioral_questions)):
            if i >= len(scenario_templates):
                break
                
            template = scenario_templates[i]
            role = random.choice(roles)
            skill = random.choice(skills) if skills else random.choice(quality_keywords)
            action = random.choice(self.action_mapping["technical"])
            outcome = random.choice(outcomes)
            challenge = random.choice(self.situational_verbes)
            problem = random.choice(problems)
            requirement = random.choice(requirements)
            limitation = random.choice(limitations)
            
            question_text = template.replace("{role}", role).replace("{action}", action).replace(
                "{skill}", skill).replace("{outcome}", outcome).replace("{challenge}", challenge).replace(
                "{problem}", problem).replace("{requirement}", requirement).replace("{limitation}", limitation)
            
            situational_questions.append({
                "question": question_text,
                "type": "Situational",
                "difficulty": difficulty.lower(),
                "scenario": skill,
                "domain": domain
            })
        
        questions.extend(technical_questions)
        questions.extend(behavioral_questions)
        questions.extend(situational_questions)
        
        # Shuffle and limit to requested number
        random.shuffle(questions)
        return questions[:num_questions]
    
    def generate_ml_based_questions(self, domain_analysis: Dict, num_questions: int) -> List[Dict]:
        """Generate questions using ML models (fallback to templates)"""
        questions = []
        
        if not self.qg_pipeline:
            print("ML model not available, falling back to template-based generation")
            return self.generate_template_based_questions(domain_analysis, num_questions, "medium")
        
        keywords = domain_analysis.get("keywords", [])
        requirements_text = domain_analysis.get("requirements_text", "")
        
        if not requirements_text or not keywords:
            return self.generate_template_based_questions(domain_analysis, num_questions, "medium")
        
        try:
            # Create context for question generation
            context_sentences = requirements_text.split('.')[:3]  # Take first 3 sentences
            context = '. '.join(context_sentences)
            
            # Generate questions based on context
            for keyword in keywords[:num_questions]:
                if len(keyword.split()) > 2:  # Skip multi-word keywords
                    continue
                    
                prompt = f"Given this job requirement: '{context}' Generate a professional interview question about {keyword}:"
                
                try:
                    # Generate with ML model
                    result = self.qg_pipeline(prompt, max_length=len(prompt.split()) + 50, num_return_sequences=1, 
                                            temperature=0.7, do_sample=True, pad_token_id=self.qg_pipeline.tokenizer.eos_token_id)
                    
                    generated_text = result[0]['generated_text']
                    question = generated_text.replace(prompt, '').strip()
                    
                    # Clean up the question
                    if question:
                        question = question.split('\n')[0].strip()
                        question = re.sub(r'[^\w\s.,!?]+', '', question)
                        
                        questions.append({
                            "question": question,
                            "type": "ML-Generated",
                            "difficulty": "medium",
                            "keyword": keyword,
                            "domain": domain_analysis.get("domain", "general")
                        })
                
                except Exception as e:
                    print(f"ML generation failed for {keyword}: {e}")
                    continue
        
        except Exception as e:
            print(f"ML generation process failed: {e}")
            return self.generate_template_based_questions(domain_analysis, num_questions, "medium")
        
        return questions
    
    def generate_hybrid_questions(self, domain_analysis: Dict, num_questions: int = 10, difficulty: str = "medium") -> List[Dict]:
        """Generate questions using hybrid approach"""
        total_questions = []
        
        # Split between template-based and ML-based
        template_count = int(num_questions * 0.7)  # 70% template-based
        ml_count = num_questions - template_count
        
        # Generate template-based questions
        template_questions = self.generate_template_based_questions(domain_analysis, template_count, difficulty)
        total_questions.extend(template_questions)
        
        # Generate ML-based questions
        if ml_count > 0:
            ml_questions = self.generate_ml_based_questions(domain_analysis, ml_count)
            total_questions.extend(ml_questions)
        
        # Remove duplicates and add metadata
        seen_questions = set()
        unique_questions = []
        
        for q in total_questions:
            question_text = q["question"].lower()
            if question_text not in seen_questions:
                seen_questions.add(question_text)
                q["id"] = len(unique_questions) + 1
                unique_questions.append(q)
        
        return unique_questions[:num_questions]
    
    def improve_question_difficulty(self, questions: List[Dict], difficulty: str) -> List[Dict]:
        """Enhance questions based on difficulty level"""
        enhanced_questions = []
        
        for q in questions:
            base_question = q["question"]
            
            if difficulty == "easy":
                # Simplify language and focus on basics
                if "How would you" in base_question:
                    enhanced_q = base_question.replace("How would you", "Can you explain")
                elif "Describe" in base_question:
                    enhanced_q = base_question.replace("Describe", "Tell me about")
                else:
                    enhanced_q = f"Can you explain {base_question.lower()}"
                    
            elif difficulty == "hard":
                # Add complexity and depth
                if "How would you" in base_question:
                    enhanced_q = base_question + " Provide specific examples and how you would measure success."
                elif "Describe" in base_question:
                    enhanced_q = base_question + " Focus on challenges faced and lessons learned."
                else:
                    enhanced_q = f"In a complex scenario, {base_question.lower()} Walk through your analytical process."
            
            else:  # medium
                enhanced_q = base_question
            
            q["question"] = enhanced_q
            q["difficulty"] = difficulty.lower()
            enhanced_questions.append(q)
        
        return enhanced_questions


def generate_questions_for_domain(domain: str, num_questions: int, difficulty: str) -> List[Dict]:
    """Generate domain-specific questions"""
    generator = QuestionGenerator()
    
    # Domain-specific contexts
    domain_contexts = {
        "data_science": {
            "keywords": ["machine learning", "statistics", "python", "data analysis", "visualization"],
            "skills": ["python", "r", "sql", "pandas", "numpy", "scikit-learn", "tensorflow"],
            "domain": "data_science"
        },
        "software_engineering": {
            "keywords": ["programming", "development", "software lifecycle", "testing", "debugging"],
            "skills": ["javascript", "python", "java", "react", "node.js", "sql", "git"],
            "domain": "software_engineering"
        },
        "marketing": {
            "keywords": ["digital marketing", "seo", "branding", "analytics", "social media"],
            "skills": ["google analytics", "facebook ads", "content marketing", "seo"],
            "domain": "marketing"
        },
        "hr": {
            "keywords": ["recruitment", "talent management", "employee relations", "training"],
            "skills": ["recruitment", "performance management", "hr analytics"],
            "domain": "hr"
        },
        "finance": {
            "keywords": ["financial modeling", "risk management", "investment analysis", "budgeting"],
            "skills": ["excel", "vba", "financial reporting", "forecasting", "valuation"],
            "domain": "finance"
        },
        "healthcare": {
            "keywords": ["medical coding", "health informatics", "clinical research", "patient care"],
            "skills": ["electronic health records", "medical devices", "healthcare compliance"],
            "domain": "healthcare"
        },
        "operations": {
            "keywords": ["supply chain", "logistics", "project management", "lean six sigma"],
            "skills": ["procurement", "inventory management", "quality control", "continuous improvement"],
            "domain": "operations"
        },
        "sales": {
            "keywords": ["sales strategy", "account management", "lead generation", "business development"],
            "skills": ["cold calling", "negotiation", "sales forecasting", "client relations"],
            "domain": "sales"
        }
    }
    
    context = domain_contexts.get(domain.lower(), domain_contexts["software_engineering"])
    return generator.generate_hybrid_questions(context, num_questions, difficulty)
