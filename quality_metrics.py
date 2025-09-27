import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
import numpy as np
import re
from collections import Counter
import string

class QualityMetrics:
    """Calculate text quality metrics and readability scores"""
    
    def __init__(self):
        """Initialize the quality metrics analyzer"""
        # Ensure required NLTK data is available
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            try:
                nltk.download('stopwords', quiet=True)
                self.stop_words = set(stopwords.words('english'))
            except:
                self.stop_words = set()
    
    def count_syllables(self, word):
        """
        Count syllables in a word using a simple heuristic
        
        Args:
            word (str): Input word
            
        Returns:
            int: Number of syllables
        """
        word = word.lower().strip(string.punctuation)
        if not word:
            return 0
        
        # Simple syllable counting heuristic
        vowels = 'aeiouy'
        syllable_count = 0
        prev_was_vowel = False
        
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_was_vowel:
                syllable_count += 1
            prev_was_vowel = is_vowel
        
        # Handle silent 'e' at the end
        if word.endswith('e') and syllable_count > 1:
            syllable_count -= 1
        
        # Every word has at least one syllable
        return max(1, syllable_count)
    
    def calculate_flesch_reading_ease(self, text):
        """
        Calculate Flesch Reading Ease score
        Score ranges: 90-100 (Very Easy), 80-89 (Easy), 70-79 (Fairly Easy),
        60-69 (Standard), 50-59 (Fairly Difficult), 30-49 (Difficult), 0-29 (Very Difficult)
        
        Args:
            text (str): Input text
            
        Returns:
            float: Flesch Reading Ease score
        """
        try:
            sentences = sent_tokenize(text)
            words = word_tokenize(text)
        except:
            # Fallback to simple splitting
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            words = text.split()
        
        if not sentences or not words:
            return 0
        
        # Filter words (remove punctuation)
        words = [word for word in words if word.isalpha()]
        
        if not words:
            return 0
        
        # Count syllables
        total_syllables = sum(self.count_syllables(word) for word in words)
        
        # Calculate metrics
        avg_sentence_length = len(words) / len(sentences)
        avg_syllables_per_word = total_syllables / len(words)
        
        # Flesch Reading Ease formula
        score = 206.835 - (1.015 * avg_sentence_length) - (84.6 * avg_syllables_per_word)
        
        return max(0, min(100, score))  # Clamp between 0 and 100
    
    def calculate_flesch_kincaid_grade(self, text):
        """
        Calculate Flesch-Kincaid Grade Level
        
        Args:
            text (str): Input text
            
        Returns:
            float: Grade level (e.g., 8.5 = 8th-9th grade level)
        """
        try:
            sentences = sent_tokenize(text)
            words = word_tokenize(text)
        except:
            # Fallback to simple splitting
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            words = text.split()
        
        if not sentences or not words:
            return 0
        
        # Filter words (remove punctuation)
        words = [word for word in words if word.isalpha()]
        
        if not words:
            return 0
        
        # Count syllables
        total_syllables = sum(self.count_syllables(word) for word in words)
        
        # Calculate metrics
        avg_sentence_length = len(words) / len(sentences)
        avg_syllables_per_word = total_syllables / len(words)
        
        # Flesch-Kincaid Grade Level formula
        grade = (0.39 * avg_sentence_length) + (11.8 * avg_syllables_per_word) - 15.59
        
        return max(0, grade)
    
    def calculate_complexity_metrics(self, text):
        """
        Calculate various text complexity metrics
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Dictionary of complexity metrics
        """
        try:
            sentences = sent_tokenize(text)
            words = word_tokenize(text)
        except:
            # Fallback to simple splitting
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            words = text.split()
        
        if not sentences or not words:
            return {
                'avg_sentence_length': 0,
                'avg_word_length': 0,
                'avg_syllables_per_word': 0,
                'complex_words_ratio': 0,
                'lexical_diversity': 0
            }
        
        # Filter words (remove punctuation)
        alpha_words = [word.lower() for word in words if word.isalpha()]
        
        if not alpha_words:
            return {
                'avg_sentence_length': 0,
                'avg_word_length': 0,
                'avg_syllables_per_word': 0,
                'complex_words_ratio': 0,
                'lexical_diversity': 0
            }
        
        # Calculate metrics
        avg_sentence_length = len(alpha_words) / len(sentences)
        avg_word_length = sum(len(word) for word in alpha_words) / len(alpha_words)
        
        # Syllable metrics
        syllable_counts = [self.count_syllables(word) for word in alpha_words]
        avg_syllables_per_word = sum(syllable_counts) / len(syllable_counts)
        
        # Complex words (3+ syllables)
        complex_words = sum(1 for count in syllable_counts if count >= 3)
        complex_words_ratio = complex_words / len(alpha_words)
        
        # Lexical diversity (unique words / total words)
        unique_words = len(set(alpha_words))
        lexical_diversity = unique_words / len(alpha_words)
        
        return {
            'avg_sentence_length': avg_sentence_length,
            'avg_word_length': avg_word_length,
            'avg_syllables_per_word': avg_syllables_per_word,
            'complex_words_ratio': complex_words_ratio,
            'lexical_diversity': lexical_diversity
        }
    
    def calculate_summary_quality_metrics(self, original_text, summary_text):
        """
        Calculate quality metrics comparing summary to original text
        
        Args:
            original_text (str): Original text
            summary_text (str): Summary text
            
        Returns:
            dict: Summary quality metrics
        """
        if not original_text or not summary_text:
            return {
                'compression_ratio': 0,
                'word_coverage': 0,
                'sentence_coverage': 0,
                'vocabulary_overlap': 0,
                'content_preservation': 0
            }
        
        try:
            # Tokenize texts
            orig_sentences = sent_tokenize(original_text)
            summ_sentences = sent_tokenize(summary_text)
            orig_words = [w.lower() for w in word_tokenize(original_text) if w.isalpha()]
            summ_words = [w.lower() for w in word_tokenize(summary_text) if w.isalpha()]
        except:
            # Fallback to simple splitting
            orig_sentences = [s.strip() for s in original_text.split('.') if s.strip()]
            summ_sentences = [s.strip() for s in summary_text.split('.') if s.strip()]
            orig_words = [w.lower() for w in original_text.split() if w.isalpha()]
            summ_words = [w.lower() for w in summary_text.split() if w.isalpha()]
        
        if not orig_words or not summ_words:
            return {
                'compression_ratio': 0,
                'word_coverage': 0,
                'sentence_coverage': 0,
                'vocabulary_overlap': 0,
                'content_preservation': 0
            }
        
        # Compression ratio
        compression_ratio = len(summ_words) / len(orig_words)
        
        # Word coverage (how many original words appear in summary)
        orig_word_set = set(orig_words)
        summ_word_set = set(summ_words)
        word_coverage = len(orig_word_set & summ_word_set) / len(orig_word_set)
        
        # Sentence coverage (estimate based on overlapping content)
        sentence_coverage = len(summ_sentences) / len(orig_sentences)
        
        # Vocabulary overlap (Jaccard similarity)
        vocabulary_overlap = len(orig_word_set & summ_word_set) / len(orig_word_set | summ_word_set)
        
        # Content preservation (weighted combination of metrics)
        content_preservation = (word_coverage * 0.4 + vocabulary_overlap * 0.3 + 
                              min(1.0, sentence_coverage * 2) * 0.3)
        
        return {
            'compression_ratio': compression_ratio,
            'word_coverage': word_coverage,
            'sentence_coverage': sentence_coverage,
            'vocabulary_overlap': vocabulary_overlap,
            'content_preservation': content_preservation
        }
    
    def get_readability_interpretation(self, flesch_score):
        """
        Get human-readable interpretation of Flesch Reading Ease score
        
        Args:
            flesch_score (float): Flesch Reading Ease score
            
        Returns:
            dict: Interpretation with level and description
        """
        if flesch_score >= 90:
            return {'level': 'Very Easy', 'description': '5th grade level', 'color': 'green'}
        elif flesch_score >= 80:
            return {'level': 'Easy', 'description': '6th grade level', 'color': 'lightgreen'}
        elif flesch_score >= 70:
            return {'level': 'Fairly Easy', 'description': '7th grade level', 'color': 'yellow'}
        elif flesch_score >= 60:
            return {'level': 'Standard', 'description': '8th-9th grade level', 'color': 'orange'}
        elif flesch_score >= 50:
            return {'level': 'Fairly Difficult', 'description': '10th-12th grade level', 'color': 'darkorange'}
        elif flesch_score >= 30:
            return {'level': 'Difficult', 'description': 'College level', 'color': 'red'}
        else:
            return {'level': 'Very Difficult', 'description': 'Graduate level', 'color': 'darkred'}
    
    def analyze_text_quality(self, text, is_summary=False, original_text=None):
        """
        Perform comprehensive quality analysis of text
        
        Args:
            text (str): Text to analyze
            is_summary (bool): Whether this is a summary text
            original_text (str): Original text (for summary comparison)
            
        Returns:
            dict: Complete quality analysis
        """
        if not text or not text.strip():
            return {
                'readability': {
                    'flesch_reading_ease': 0,
                    'flesch_kincaid_grade': 0,
                    'interpretation': self.get_readability_interpretation(0)
                },
                'complexity': {
                    'avg_sentence_length': 0,
                    'avg_word_length': 0,
                    'avg_syllables_per_word': 0,
                    'complex_words_ratio': 0,
                    'lexical_diversity': 0
                },
                'summary_quality': None
            }
        
        # Calculate readability scores
        flesch_score = self.calculate_flesch_reading_ease(text)
        fk_grade = self.calculate_flesch_kincaid_grade(text)
        interpretation = self.get_readability_interpretation(flesch_score)
        
        # Calculate complexity metrics
        complexity = self.calculate_complexity_metrics(text)
        
        # Calculate summary quality if applicable
        summary_quality = None
        if is_summary and original_text:
            summary_quality = self.calculate_summary_quality_metrics(original_text, text)
        
        return {
            'readability': {
                'flesch_reading_ease': flesch_score,
                'flesch_kincaid_grade': fk_grade,
                'interpretation': interpretation
            },
            'complexity': complexity,
            'summary_quality': summary_quality
        }