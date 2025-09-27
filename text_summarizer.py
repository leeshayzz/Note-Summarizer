import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter, defaultdict
import numpy as np
import string
import re

class TextSummarizer:
    def __init__(self):
        """Initialize the text summarizer with required NLTK components"""
        # Ensure required NLTK data is available
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """
        Preprocess text by cleaning and tokenizing
        
        Args:
            text (str): Raw input text
            
        Returns:
            tuple: (cleaned_text, sentences, words)
        """
        # Remove extra whitespace and normalize
        cleaned_text = re.sub(r'\s+', ' ', text.strip())
        
        # Tokenize into sentences
        sentences = sent_tokenize(cleaned_text)
        
        # Tokenize into words and clean
        words = word_tokenize(cleaned_text.lower())
        
        # Remove punctuation and stop words
        words = [
            word for word in words 
            if word not in string.punctuation 
            and word not in self.stop_words
            and word.isalpha()
            and len(word) > 2
        ]
        
        return cleaned_text, sentences, words
    
    def calculate_word_frequency(self, words):
        """
        Calculate word frequency distribution
        
        Args:
            words (list): List of preprocessed words
            
        Returns:
            dict: Word frequency dictionary
        """
        word_freq = Counter(words)
        
        # Normalize frequencies
        max_freq = max(word_freq.values()) if word_freq else 1
        normalized_freq = {word: freq/max_freq for word, freq in word_freq.items()}
        
        return normalized_freq
    
    def score_sentences(self, sentences, word_freq):
        """
        Score sentences based on word frequency and other factors
        
        Args:
            sentences (list): List of sentences
            word_freq (dict): Word frequency dictionary
            
        Returns:
            dict: Sentence scores
        """
        sentence_scores = {}
        
        for i, sentence in enumerate(sentences):
            # Tokenize sentence
            words = word_tokenize(sentence.lower())
            words = [
                word for word in words 
                if word not in string.punctuation 
                and word not in self.stop_words
                and word.isalpha()
            ]
            
            if not words:
                sentence_scores[i] = 0
                continue
            
            # Calculate base score from word frequencies
            word_score = sum(word_freq.get(word, 0) for word in words)
            
            # Normalize by sentence length to avoid bias toward long sentences
            base_score = word_score / len(words)
            
            # Apply additional scoring factors
            
            # Position bonus: sentences at beginning and end are often important
            position_bonus = 0
            total_sentences = len(sentences)
            if i < total_sentences * 0.1:  # First 10%
                position_bonus = 0.2
            elif i > total_sentences * 0.9:  # Last 10%
                position_bonus = 0.1
            
            # Length penalty: very short or very long sentences are less likely to be important
            sentence_length = len(words)
            length_factor = 1.0
            if sentence_length < 5:
                length_factor = 0.5
            elif sentence_length > 30:
                length_factor = 0.8
            
            # Numerical content bonus: sentences with numbers might be important
            numerical_bonus = 0.1 if any(char.isdigit() for char in sentence) else 0
            
            # Final score calculation
            final_score = (base_score + position_bonus + numerical_bonus) * length_factor
            
            sentence_scores[i] = final_score
        
        return sentence_scores
    
    def select_top_sentences(self, sentences, sentence_scores, summary_ratio):
        """
        Select top sentences for summary based on scores
        
        Args:
            sentences (list): List of original sentences
            sentence_scores (dict): Sentence scores
            summary_ratio (float): Ratio of sentences to include in summary
            
        Returns:
            tuple: (selected_sentences_indices, selected_sentences)
        """
        # Calculate number of sentences for summary
        num_sentences = max(1, int(len(sentences) * summary_ratio))
        
        # Sort sentences by score (descending)
        sorted_sentences = sorted(
            sentence_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Select top sentences
        selected_indices = sorted([idx for idx, score in sorted_sentences[:num_sentences]])
        selected_sentences = [sentences[idx] for idx in selected_indices]
        
        return selected_indices, selected_sentences
    
    def summarize(self, text, summary_ratio=0.3):
        """
        Generate extractive summary of the input text
        
        Args:
            text (str): Input text to summarize
            summary_ratio (float): Ratio of original text to include in summary (0.1 to 0.5)
            
        Returns:
            tuple: (summary_text, important_sentences)
        """
        if not text or not text.strip():
            return "No text provided for summarization.", []
        
        # Preprocess text
        cleaned_text, sentences, words = self.preprocess_text(text)
        
        if len(sentences) <= 1:
            return text, sentences
        
        # Calculate word frequency
        word_freq = self.calculate_word_frequency(words)
        
        if not word_freq:
            return "Unable to process text - no valid words found.", []
        
        # Score sentences
        sentence_scores = self.score_sentences(sentences, word_freq)
        
        # Select top sentences
        selected_indices, selected_sentences = self.select_top_sentences(
            sentences, sentence_scores, summary_ratio
        )
        
        # Create summary by joining selected sentences
        summary = ' '.join(selected_sentences)
        
        return summary, selected_sentences
    
    def get_text_statistics(self, text):
        """
        Get basic statistics about the text
        
        Args:
            text (str): Input text
            
        Returns:
            dict: Text statistics
        """
        if not text:
            return {
                'character_count': 0,
                'word_count': 0,
                'sentence_count': 0,
                'paragraph_count': 0
            }
        
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        return {
            'character_count': len(text),
            'word_count': len([w for w in words if w.isalpha()]),
            'sentence_count': len(sentences),
            'paragraph_count': len(paragraphs)
        }
