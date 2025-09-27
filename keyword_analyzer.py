import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.tag import pos_tag
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from collections import Counter, defaultdict
import numpy as np
import string
import re

class KeywordAnalyzer:
    """Extract keywords and perform topic modeling on text"""
    
    def __init__(self):
        """Initialize the keyword analyzer with required NLTK components"""
        # Ensure required NLTK data is available
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_words = set(stopwords.words('english'))
        
        # Download required NLTK resources
        self._ensure_nltk_resources()
    
    def _ensure_nltk_resources(self):
        """Ensure all required NLTK resources are available"""
        resources = [
            ('tokenizers/punkt', 'punkt'),
            ('corpora/stopwords', 'stopwords'),
            ('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng'),
            ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger')
        ]
        
        for resource_path, resource_name in resources:
            try:
                nltk.data.find(resource_path)
            except LookupError:
                try:
                    nltk.download(resource_name, quiet=True)
                except:
                    pass  # Silently fail for optional resources
    
    def preprocess_for_keywords(self, text):
        """
        Preprocess text for keyword extraction
        
        Args:
            text (str): Input text
            
        Returns:
            list: List of preprocessed words
        """
        try:
            # Tokenize and clean
            words = word_tokenize(text.lower())
        except LookupError:
            # Fall back to simple splitting if tokenizer fails
            words = text.lower().split()
        except Exception:
            # Handle any other tokenization errors
            words = text.lower().split()
        
        # Remove punctuation, stop words, and short words
        words = [
            word for word in words 
            if word not in string.punctuation 
            and word not in self.stop_words
            and word.isalpha()
            and len(word) > 2
        ]
        
        return words
    
    def extract_keywords_frequency(self, text, num_keywords=10):
        """
        Extract keywords using frequency-based method
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to extract
            
        Returns:
            list: List of tuples (keyword, frequency)
        """
        words = self.preprocess_for_keywords(text)
        
        if not words:
            return []
        
        # Count word frequencies
        word_freq = Counter(words)
        
        # Get top keywords
        top_keywords = word_freq.most_common(num_keywords)
        
        return top_keywords
    
    def extract_keywords_tfidf(self, text, num_keywords=10):
        """
        Extract keywords using TF-IDF method
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to extract
            
        Returns:
            list: List of tuples (keyword, score)
        """
        # Split text into sentences for TF-IDF analysis
        try:
            sentences = sent_tokenize(text)
        except LookupError:
            # Fall back to simple sentence splitting
            sentences = [s.strip() for s in text.split('.') if s.strip()]
        except Exception:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        if len(sentences) < 2:
            # Fall back to frequency method for very short texts
            return self.extract_keywords_frequency(text, num_keywords)
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=1000,
            ngram_range=(1, 2),  # Include both single words and bigrams
            min_df=1,
            max_df=0.8
        )
        
        try:
            # Fit TF-IDF on sentences
            tfidf_matrix = vectorizer.fit_transform(sentences)
            
            # Get feature names and their average TF-IDF scores
            feature_names = vectorizer.get_feature_names_out()
            # Use sparse-safe averaging to avoid full densification
            if hasattr(tfidf_matrix, 'mean'):
                mean_scores = np.array(tfidf_matrix.mean(axis=0)).flatten()
            else:
                # Fallback for very old scipy versions
                mean_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Create keyword-score pairs
            keyword_scores = list(zip(feature_names, mean_scores))
            
            # Sort by score (descending) and get top keywords
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            return keyword_scores[:num_keywords]
            
        except Exception:
            # Fall back to frequency method if TF-IDF fails
            return self.extract_keywords_frequency(text, num_keywords)
    
    def extract_keywords_pos(self, text, num_keywords=10):
        """
        Extract keywords using Part-of-Speech tagging (focus on nouns and adjectives)
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to extract
            
        Returns:
            list: List of tuples (keyword, frequency)
        """
        try:
            words = word_tokenize(text.lower())
            
            # Remove punctuation and stop words
            words = [
                word for word in words 
                if word not in string.punctuation 
                and word not in self.stop_words
                and word.isalpha()
                and len(word) > 2
            ]
            
            if not words:
                return []
            
            # Get POS tags with error handling
            try:
                pos_tags = pos_tag(words)
            except LookupError:
                # Fall back to frequency-based if POS tagging fails
                return self.extract_keywords_frequency(text, num_keywords)
            
            # Filter for important POS tags (nouns, adjectives, proper nouns)
            important_pos = ['NN', 'NNS', 'NNP', 'NNPS', 'JJ', 'JJR', 'JJS']
            filtered_words = [
                word for word, pos in pos_tags 
                if pos in important_pos
            ]
            
            # Count frequencies
            word_freq = Counter(filtered_words)
            
            return word_freq.most_common(num_keywords)
            
        except Exception:
            # Fall back to frequency-based method on any error
            return self.extract_keywords_frequency(text, num_keywords)
    
    def extract_keywords_combined(self, text, num_keywords=10):
        """
        Extract keywords using a combination of methods
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to extract
            
        Returns:
            dict: Dictionary with different keyword extraction methods
        """
        if not text or not text.strip():
            return {
                'frequency': [],
                'tfidf': [],
                'pos': [],
                'combined': []
            }
        
        # Get keywords from different methods
        freq_keywords = self.extract_keywords_frequency(text, num_keywords)
        tfidf_keywords = self.extract_keywords_tfidf(text, num_keywords)
        pos_keywords = self.extract_keywords_pos(text, num_keywords)
        
        # Combine and score keywords
        keyword_scores = defaultdict(float)
        
        # Weight the different methods
        for keyword, score in freq_keywords:
            keyword_scores[keyword] += score * 0.3
        
        for keyword, score in tfidf_keywords:
            keyword_scores[keyword] += score * 0.5
        
        for keyword, score in pos_keywords:
            keyword_scores[keyword] += score * 0.2
        
        # Sort combined keywords
        combined_keywords = sorted(
            keyword_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:num_keywords]
        
        return {
            'frequency': freq_keywords,
            'tfidf': tfidf_keywords,
            'pos': pos_keywords,
            'combined': combined_keywords
        }
    
    def extract_topic_keywords(self, text, num_topics=3, num_keywords_per_topic=5):
        """
        Extract topic-based keywords using simple clustering
        
        Args:
            text (str): Input text
            num_topics (int): Number of topics to identify
            num_keywords_per_topic (int): Keywords per topic
            
        Returns:
            list: List of topics with their keywords
        """
        try:
            sentences = sent_tokenize(text)
        except LookupError:
            # Fall back to simple sentence splitting
            sentences = [s.strip() for s in text.split('.') if s.strip()]
        except Exception:
            sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        if len(sentences) < num_topics:
            # Not enough content for topic modeling
            keywords = self.extract_keywords_combined(text, num_topics * num_keywords_per_topic)
            return [
                {
                    'topic_id': 1,
                    'keywords': keywords['combined'][:num_keywords_per_topic],
                    'description': 'Main Topic'
                }
            ]
        
        try:
            # Use CountVectorizer for LDA (better for topic modeling than TF-IDF)
            vectorizer = CountVectorizer(
                stop_words='english',
                max_features=100,
                min_df=1,
                max_df=0.8
            )
            
            count_matrix = vectorizer.fit_transform(sentences)
            
            # Use LDA for topic modeling
            lda = LatentDirichletAllocation(
                n_components=num_topics,
                random_state=42,
                max_iter=10
            )
            
            lda.fit(count_matrix)
            
            # Extract keywords for each topic
            feature_names = vectorizer.get_feature_names_out()
            topics = []
            
            for topic_idx, topic in enumerate(lda.components_):
                # Get top keywords for this topic
                top_keywords_idx = topic.argsort()[-num_keywords_per_topic:][::-1]
                top_keywords = [
                    (feature_names[i], topic[i]) 
                    for i in top_keywords_idx
                ]
                
                topics.append({
                    'topic_id': topic_idx + 1,
                    'keywords': top_keywords,
                    'description': f'Topic {topic_idx + 1}'
                })
            
            return topics
            
        except Exception:
            # Fall back to simple frequency-based topics
            keywords = self.extract_keywords_combined(text, num_topics * num_keywords_per_topic)
            
            # Split keywords into topics
            all_keywords = keywords['combined']
            topics = []
            
            for i in range(num_topics):
                start_idx = i * num_keywords_per_topic
                end_idx = (i + 1) * num_keywords_per_topic
                topic_keywords = all_keywords[start_idx:end_idx]
                
                if topic_keywords:
                    topics.append({
                        'topic_id': i + 1,
                        'keywords': topic_keywords,
                        'description': f'Topic {i + 1}'
                    })
            
            return topics
    
    def analyze_text(self, text, num_keywords=10, num_topics=3):
        """
        Perform comprehensive keyword and topic analysis
        
        Args:
            text (str): Input text
            num_keywords (int): Number of keywords to extract
            num_topics (int): Number of topics to identify
            
        Returns:
            dict: Complete analysis results
        """
        if not text or not text.strip():
            return {
                'keywords': {
                    'frequency': [],
                    'tfidf': [],
                    'pos': [],
                    'combined': []
                },
                'topics': [],
                'statistics': {
                    'total_words': 0,
                    'unique_words': 0,
                    'sentences': 0
                }
            }
        
        # Extract keywords using different methods
        keywords = self.extract_keywords_combined(text, num_keywords)
        
        # Extract topics
        topics = self.extract_topic_keywords(text, num_topics)
        
        # Calculate text statistics with error handling
        try:
            words = self.preprocess_for_keywords(text)
            total_words = len(words)
            unique_words = len(set(words))
        except Exception:
            total_words = 0
            unique_words = 0
        
        try:
            sentences = sent_tokenize(text)
            sentence_count = len(sentences)
        except LookupError:
            # Fall back to simple sentence counting
            sentence_count = len([s for s in text.split('.') if s.strip()])
        except Exception:
            sentence_count = 0
        
        statistics = {
            'total_words': total_words,
            'unique_words': unique_words,
            'sentences': sentence_count
        }
        
        return {
            'keywords': keywords,
            'topics': topics,
            'statistics': statistics
        }