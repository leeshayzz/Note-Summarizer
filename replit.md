# Overview

The AI Note Summarizer is a Python-based text summarization application built with Streamlit. It provides advanced extractive text summarization capabilities with support for multiple file formats (PDF, DOCX, RTF, TXT), keyword analysis, topic modeling, and quality metrics assessment. The application allows users to upload documents or paste text directly, generate summaries with customizable parameters, and export results as PDF reports.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
The application uses Streamlit as the web framework, providing a simple and interactive user interface. The main application logic is centralized in `app.py`, which orchestrates all components and handles user interactions, file uploads, and result display.

## Text Processing Pipeline
The system implements a modular architecture with specialized components:

- **TextSummarizer**: Core extractive summarization using frequency-based and TF-IDF algorithms
- **AbstractiveSummarizer**: Enhanced extractive methods with advanced preprocessing and sentence ranking
- **FileParser**: Multi-format document parsing supporting PDF, DOCX, RTF, and plain text files
- **KeywordAnalyzer**: TF-IDF-based keyword extraction and topic modeling using Latent Dirichlet Allocation
- **QualityMetrics**: Text quality assessment including readability scores and complexity metrics

## Algorithm Design
The summarization employs multiple extractive approaches:
- Frequency-based sentence scoring using word importance
- TF-IDF vectorization with cosine similarity for sentence ranking  
- Advanced preprocessing with stop word removal and text normalization
- Configurable summary length and sentence selection algorithms

## Data Processing
Text processing utilizes NLTK for natural language operations including tokenization, part-of-speech tagging, and stop word filtering. Scikit-learn provides machine learning components for vectorization, similarity calculations, and topic modeling.

## Output Generation
The system generates comprehensive results including summary text, extracted keywords, topic analysis, and quality metrics. PDF report generation uses ReportLab for formatted document output with original text and summary comparison.

# External Dependencies

## Natural Language Processing
- **NLTK**: Core NLP operations including tokenization, stop words, and POS tagging
- **scikit-learn**: Machine learning algorithms for TF-IDF vectorization, cosine similarity, and LDA topic modeling

## File Processing
- **PyPDF2**: PDF document parsing and text extraction
- **python-docx**: Microsoft Word document processing
- **striprtf**: RTF file format parsing

## Web Framework
- **Streamlit**: Web application framework for user interface and interaction handling

## Document Generation  
- **ReportLab**: PDF generation for formatted summary reports with custom styling

## Data Processing
- **NumPy**: Numerical operations and array processing for algorithm computations