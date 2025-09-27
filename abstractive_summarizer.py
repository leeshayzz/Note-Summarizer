import warnings
import re
import numpy as np
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string

class AbstractiveSummarizer:
    """Generate enhanced extractive summaries with advanced algorithms"""
    
    def __init__(self, algorithm="advanced_extractive"):
        """
        Initialize the summarizer with advanced extractive methods
        
        Args:
            algorithm (str): Summarization algorithm to use
        """
        self.algorithm = algorithm
        self.is_loaded = True  # Always available since we're using built-in methods
        
        # Initialize NLTK resources
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            try:
                import nltk
                nltk.download('stopwords', quiet=True)
                self.stop_words = set(stopwords.words('english'))
            except:
                self.stop_words = set()
        
        # Suppress warnings for cleaner output
        warnings.filterwarnings('ignore', category=UserWarning)
    
    def load_model(self):
        """
        Check if the summarizer is ready (always True for extractive methods)
        
        Returns:
            bool: True if summarizer is ready
        """
        return True
    
    def preprocess_text(self, text):
        """
        Preprocess text for summarization
        
        Args:
            text (str): Input text
            
        Returns:
            str: Preprocessed text
        """
        # Clean up the text
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove excessive line breaks
        text = re.sub(r'\n+', ' ', text)
        
        # Ensure text ends with proper punctuation
        if not text.endswith(('.', '!', '?')):
            text += '.'
        
        return text
    
    def calculate_sentence_similarity(self, sentences):
        """
        Calculate similarity matrix between sentences using TF-IDF and cosine similarity
        
        Args:
            sentences (list): List of sentences
            
        Returns:
            numpy.ndarray: Similarity matrix
        """
        if len(sentences) <= 1:
            return np.array([[1.0]])
        
        try:
            # Create TF-IDF vectors
            vectorizer = TfidfVectorizer(
                stop_words='english',
                lowercase=True,
                max_features=1000
            )
            
            tfidf_matrix = vectorizer.fit_transform(sentences)
            
            # Calculate cosine similarity matrix
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            return similarity_matrix
            
        except Exception:
            # Fallback to simple word overlap similarity
            return self.calculate_word_overlap_similarity(sentences)
    
    def calculate_word_overlap_similarity(self, sentences):
        """
        Calculate similarity based on word overlap (fallback method)
        
        Args:
            sentences (list): List of sentences
            
        Returns:
            numpy.ndarray: Similarity matrix
        """
        n = len(sentences)
        similarity_matrix = np.zeros((n, n))
        
        # Preprocess sentences
        processed_sentences = []
        for sentence in sentences:
            try:
                words = set(word_tokenize(sentence.lower()))
                words = words - self.stop_words - set(string.punctuation)
                processed_sentences.append(words)
            except:
                words = set(sentence.lower().split()) - self.stop_words
                processed_sentences.append(words)
        
        # Calculate Jaccard similarity
        for i in range(n):
            for j in range(n):
                if i == j:
                    similarity_matrix[i][j] = 1.0
                else:
                    words_i = processed_sentences[i]
                    words_j = processed_sentences[j]
                    if len(words_i) == 0 and len(words_j) == 0:
                        similarity_matrix[i][j] = 1.0
                    elif len(words_i) == 0 or len(words_j) == 0:
                        similarity_matrix[i][j] = 0.0
                    else:
                        intersection = len(words_i & words_j)
                        union = len(words_i | words_j)
                        similarity_matrix[i][j] = intersection / union if union > 0 else 0.0
        
        return similarity_matrix
    
    def textrank_summarization(self, text, summary_ratio=0.3):
        """
        Generate summary using TextRank algorithm
        
        Args:
            text (str): Input text
            summary_ratio (float): Ratio of sentences to include
            
        Returns:
            tuple: (summary, selected_sentences)
        """
        try:
            sentences = sent_tokenize(text)
        except:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        if len(sentences) <= 2:
            return ' '.join(sentences), sentences
        
        # Calculate similarity matrix
        similarity_matrix = self.calculate_sentence_similarity(sentences)
        
        # Apply TextRank algorithm (simplified version)
        scores = np.zeros(len(sentences))
        damping_factor = 0.85
        max_iterations = 100
        tolerance = 1e-6
        
        # Initialize scores
        scores.fill(1.0 / len(sentences))
        
        # Iterate to convergence
        for iteration in range(max_iterations):
            prev_scores = scores.copy()
            
            for i in range(len(sentences)):
                rank_sum = 0.0
                for j in range(len(sentences)):
                    if i != j and similarity_matrix[j][i] > 0:
                        # Normalize by sum of outgoing edges
                        outgoing_sum = np.sum(similarity_matrix[j])
                        if outgoing_sum > 0:
                            rank_sum += (similarity_matrix[j][i] / outgoing_sum) * prev_scores[j]
                
                scores[i] = (1 - damping_factor) / len(sentences) + damping_factor * rank_sum
            
            # Check for convergence
            if np.allclose(scores, prev_scores, atol=tolerance):
                break
        
        # Select top sentences
        num_sentences = max(1, int(len(sentences) * summary_ratio))
        top_indices = np.argsort(scores)[-num_sentences:]
        top_indices = sorted(top_indices)  # Maintain original order
        
        selected_sentences = [sentences[i] for i in top_indices]
        summary = ' '.join(selected_sentences)
        
        return summary, selected_sentences
    
    def centroid_based_summarization(self, text, summary_ratio=0.3):
        """
        Generate summary using centroid-based approach
        
        Args:
            text (str): Input text
            summary_ratio (float): Ratio of sentences to include
            
        Returns:
            tuple: (summary, selected_sentences)
        """
        try:
            sentences = sent_tokenize(text)
        except:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        if len(sentences) <= 2:
            return ' '.join(sentences), sentences
        
        try:
            # Create TF-IDF vectors
            vectorizer = TfidfVectorizer(
                stop_words='english',
                lowercase=True,
                max_features=1000
            )
            
            tfidf_matrix = vectorizer.fit_transform(sentences)
            
            # Calculate centroid (mean vector)
            centroid = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Calculate similarity to centroid for each sentence
            scores = []
            for i in range(tfidf_matrix.shape[0]):
                sentence_vector = tfidf_matrix[i].toarray().flatten()
                # Use cosine similarity to centroid
                similarity = np.dot(sentence_vector, centroid) / (
                    np.linalg.norm(sentence_vector) * np.linalg.norm(centroid) + 1e-10
                )
                scores.append(similarity)
            
        except Exception:
            # Fallback to word frequency scoring
            word_freq = {}
            all_words = []
            
            for sentence in sentences:
                try:
                    words = word_tokenize(sentence.lower())
                except:
                    words = sentence.lower().split()
                
                words = [w for w in words if w.isalpha() and w not in self.stop_words]
                all_words.extend(words)
                
                for word in words:
                    word_freq[word] = word_freq.get(word, 0) + 1
            
            # Score sentences based on word frequencies
            scores = []
            for sentence in sentences:
                try:
                    words = word_tokenize(sentence.lower())
                except:
                    words = sentence.lower().split()
                
                words = [w for w in words if w.isalpha() and w not in self.stop_words]
                
                if words:
                    score = sum(word_freq.get(word, 0) for word in words) / len(words)
                else:
                    score = 0
                scores.append(score)
        
        # Select top sentences
        num_sentences = max(1, int(len(sentences) * summary_ratio))
        top_indices = np.argsort(scores)[-num_sentences:]
        top_indices = sorted(top_indices)  # Maintain original order
        
        selected_sentences = [sentences[i] for i in top_indices]
        summary = ' '.join(selected_sentences)
        
        return summary, selected_sentences
    
    def summarize(self, text, summary_ratio=0.3, algorithm="textrank"):
        """
        Generate enhanced extractive summary using advanced algorithms
        
        Args:
            text (str): Input text to summarize
            summary_ratio (float): Desired compression ratio (0.1 to 0.5)
            algorithm (str): Algorithm to use ("textrank", "centroid", "auto")
            
        Returns:
            tuple: (summary_text, selected_sentences)
        """
        if not text or not text.strip():
            return "No text provided for summarization.", []
        
        # Preprocess text
        cleaned_text = self.preprocess_text(text)
        
        try:
            if algorithm == "textrank":
                summary, selected_sentences = self.textrank_summarization(cleaned_text, summary_ratio)
            elif algorithm == "centroid":
                summary, selected_sentences = self.centroid_based_summarization(cleaned_text, summary_ratio)
            else:  # "auto" - choose best algorithm based on text length
                word_count = len(cleaned_text.split())
                if word_count > 500:
                    # Use TextRank for longer texts (better at finding central themes)
                    summary, selected_sentences = self.textrank_summarization(cleaned_text, summary_ratio)
                else:
                    # Use centroid-based for shorter texts (more precise)
                    summary, selected_sentences = self.centroid_based_summarization(cleaned_text, summary_ratio)
            
            # Fallback if summary is empty
            if not summary.strip():
                try:
                    sentences = sent_tokenize(cleaned_text)
                except:
                    sentences = [s.strip() for s in cleaned_text.split('.') if s.strip()]
                
                # Take first few sentences as fallback
                num_sentences = max(1, int(len(sentences) * summary_ratio))
                selected_sentences = sentences[:num_sentences]
                summary = ' '.join(selected_sentences)
            
            return summary, selected_sentences
            
        except Exception as e:
            # Ultimate fallback
            try:
                sentences = sent_tokenize(cleaned_text)
            except:
                sentences = [s.strip() for s in cleaned_text.split('.') if s.strip()]
            
            num_sentences = max(1, int(len(sentences) * summary_ratio))
            selected_sentences = sentences[:num_sentences]
            summary = ' '.join(selected_sentences)
            
            return summary, selected_sentences
    
    def get_available_algorithms(self):
        """
        Get list of available summarization algorithms
        
        Returns:
            dict: Available algorithms with descriptions
        """
        return {
            'textrank': {
                'name': 'TextRank',
                'description': 'Graph-based ranking algorithm that identifies central sentences',
                'best_for': 'Longer texts with multiple themes'
            },
            'centroid': {
                'name': 'Centroid-based',
                'description': 'Selects sentences most similar to the document centroid',
                'best_for': 'Shorter texts requiring precision'
            },
            'auto': {
                'name': 'Auto-select',
                'description': 'Automatically chooses the best algorithm based on text characteristics',
                'best_for': 'General use - adapts to text length and complexity'
            }
        }
    
    def get_model_info(self):
        """
        Get information about the summarizer
        
        Returns:
            dict: Summarizer information
        """
        return {
            'algorithm': self.algorithm,
            'is_loaded': self.is_loaded,
            'model_type': 'Advanced Extractive',
            'description': 'Enhanced extractive summarization with multiple algorithms',
            'available_algorithms': list(self.get_available_algorithms().keys())
        }
    
    def is_available(self):
        """
        Check if summarization is available
        
        Returns:
            bool: True if summarizer is ready
        """
        return True  # Always available since using built-in methods