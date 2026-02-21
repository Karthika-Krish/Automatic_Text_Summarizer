from flask import Flask, request, jsonify, send_from_directory
import nltk
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import os
import re
import sys
import logging
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    logger.info("✅ NLTK data downloaded successfully")
except Exception as e:
    logger.warning(f"⚠️ NLTK download issue: {e}")

# Try to import spaCy, but provide fallback if not available
try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
        spacy_available = True
        logger.info("✅ spaCy model loaded successfully")
    except OSError:
        logger.warning("⚠️ spaCy model not found. Using simple tokenizer as fallback.")
        logger.info("💡 To install spaCy model, run: python -m spacy download en_core_web_sm")
        spacy_available = False
except ImportError:
    logger.warning("⚠️ spaCy not installed. Using simple tokenizer.")
    spacy_available = False

app = Flask(__name__, static_folder='.', static_url_path='')

# Enable CORS manually
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

class TextSummarizer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    
    def preprocess_text(self, text):
        """
        Tokenize the text into sentences using spaCy or fallback to simple tokenizer
        """
        if not text or not text.strip():
            return []
            
        try:
            if spacy_available:
                doc = nlp(text)
                sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]
                return sentences
        except Exception as e:
            logger.warning(f"spaCy processing failed, using fallback: {e}")
        
        # Fallback simple sentence tokenizer
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        return sentences

    def sentence_similarity_matrix(self, sentences):
        """
        Compute a cosine similarity matrix between all sentence pairs using TF-IDF
        """
        if len(sentences) <= 1:
            return np.identity(len(sentences))
            
        try:
            sentence_vectors = self.vectorizer.fit_transform(sentences)
            similarity_matrix = cosine_similarity(sentence_vectors)
            return similarity_matrix
        except Exception as e:
            logger.error(f"Error in similarity calculation: {e}")
            # Return identity matrix as fallback
            return np.identity(len(sentences))

    def rank_sentences(self, similarity_matrix):
        """
        Rank sentences based on the sum of their similarity scores (TextRank algorithm)
        """
        try:
            # Apply TextRank-like scoring
            scores = np.sum(similarity_matrix, axis=1)
            
            # Normalize scores
            if np.max(scores) > 0:
                scores = scores / np.max(scores)
                
            return scores
        except Exception as e:
            logger.error(f"Error in ranking sentences: {e}")
            return np.ones(len(similarity_matrix))

    def generate_summary(self, text, num_sentences=3):
        """
        Generate an extractive summary by ranking and selecting top sentences
        """
        start_time = datetime.now()
        
        try:
            # Validate input
            if not text or not text.strip():
                return "Please provide some text to summarize."
                
            sentences = self.preprocess_text(text)
            
            if len(sentences) == 0:
                return "No valid sentences found in the input text."
                
            if len(sentences) <= num_sentences:
                return " ".join(sentences)  # return text as-is if too short

            logger.info(f"Processing {len(sentences)} sentences for summary")
            
            # Calculate similarity matrix
            similarity_matrix = self.sentence_similarity_matrix(sentences)
            
            # Rank sentences
            scores = self.rank_sentences(similarity_matrix)
            
            # Sort sentences by score (highest first) but maintain some original order
            ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            selected_indices = sorted(ranked_indices[:num_sentences])  # Maintain original order
            
            # Build summary from selected sentences
            summary_sentences = [sentences[i] for i in selected_indices]
            summary = " ".join(summary_sentences)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"Summary generated in {processing_time:.2f}s: {len(summary_sentences)}/{len(sentences)} sentences")
            
            return summary
            
        except Exception as e:
            logger.error(f"Error in summary generation: {e}")
            # Fallback: return first few sentences
            sentences = self.preprocess_text(text)
            return " ".join(sentences[:num_sentences])

# Initialize summarizer
summarizer = TextSummarizer()

# Serve the main HTML page
@app.route('/')
def serve_index():
    try:
        logger.info("Serving index.html")
        return send_from_directory('.', 'index.html')
    except Exception as e:
        logger.error(f"Error serving index.html: {e}")
        return """
        <html>
            <body>
                <h1>Text Summarization Service</h1>
                <p>Error: index.html not found. Please ensure it exists in the current directory.</p>
                <p>Current directory: {}</p>
            </body>
        </html>
        """.format(os.getcwd()), 500

# Debug endpoint to check file structure
@app.route('/debug')
def debug_info():
    files = os.listdir('.')
    html_files = [f for f in files if f.endswith('.html')]
    return jsonify({
        'status': 'server_running',
        'current_directory': os.getcwd(),
        'files_in_directory': files,
        'html_files': html_files,
        'index.html_exists': 'index.html' in files,
        'spacy_available': spacy_available,
        'timestamp': datetime.now().isoformat()
    })

# Health check endpoint
@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'message': 'Text Summarization API is running',
        'spacy_available': spacy_available,
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

# Main summarization API
@app.route('/api/summarize', methods=['POST', 'OPTIONS'])
def summarize_text():
    start_time = datetime.now()
    
    try:
        # Handle preflight OPTIONS request
        if request.method == 'OPTIONS':
            return jsonify({'status': 'ok'}), 200
            
        # Get request data
        if request.content_type != 'application/json':
            return jsonify({'error': 'Content-Type must be application/json'}), 400
            
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        if 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data['text']
        num_sentences = min(max(data.get('num_sentences', 3), 1), 10)  # Limit between 1-10
        
        # Validate input
        if not text or not text.strip():
            return jsonify({'error': 'Text cannot be empty'}), 400
        
        if len(text.strip()) < 50:
            return jsonify({'error': 'Text too short. Please provide at least 50 characters.'}), 400
        
        logger.info(f"Received summarization request: {len(text)} characters, {num_sentences} sentences")
        
        # Generate summary
        summary = summarizer.generate_summary(text, num_sentences)
        
        # Calculate statistics
        original_sentences = summarizer.preprocess_text(text)
        summary_sentences = summarizer.preprocess_text(summary)
        
        # Prepare response
        processing_time = (datetime.now() - start_time).total_seconds()
        
        response = {
            'summary': summary,
            'stats': {
                'original_length': len(text),
                'original_sentences': len(original_sentences),
                'original_words': len(text.split()),
                'summary_length': len(summary),
                'summary_sentences': len(summary_sentences),
                'summary_words': len(summary.split()),
                'reduction_percentage': round((1 - len(summary) / len(text)) * 100, 2) if len(text) > 0 else 0,
                'processing_time_seconds': round(processing_time, 2)
            },
            'parameters': {
                'requested_sentences': num_sentences,
                'actual_sentences': len(summary_sentences)
            }
        }
        
        logger.info(f"Summary generated successfully in {processing_time:.2f}s")
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"API Error: {e}")
        return jsonify({'error': f'An error occurred while processing your request: {str(e)}'}), 500

# Serve static files (CSS, JS, images, etc.)
@app.route('/<path:path>')
def serve_static(path):
    try:
        return send_from_directory('.', path)
    except Exception as e:
        logger.error(f"Error serving static file {path}: {e}")
        return jsonify({'error': 'File not found'}), 404

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Text Summarization Server...")
    print("="*50)
    print(f"📁 Current directory: {os.getcwd()}")
    print(f"📄 HTML files found: {[f for f in os.listdir('.') if f.endswith('.html')]}")
    print(f"🤖 spaCy Status: {'✅ Available' if spacy_available else '⚠️ Not available (using fallback)'}")
    print(f"🔧 API Health Check: http://localhost:5000/api/health")
    print(f"🐛 Debug Info: http://localhost:5000/debug")
    print(f"📝 Main Application: http://localhost:5000")
    print("="*50)
    
    try:
        # Test if index.html exists
        if not os.path.exists('index.html'):
            print("❌ WARNING: index.html not found in current directory!")
            print("💡 Please create index.html or ensure it's in the correct location")
        else:
            print("✅ index.html found - ready to serve!")
            
        # Start the server
        app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
        
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Server error: {e}")
        print("💡 Try changing the port: app.run(port=5001)")
    finally:
        print("📴 Server shutdown complete")