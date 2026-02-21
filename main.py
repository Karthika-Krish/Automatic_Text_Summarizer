import nltk
import spacy
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt')
nlp = spacy.load("en_core_web_sm")
# ✅ STEP 2: Define Preprocessing and Summarization Functions
def preprocess_text(text):
    """
    Tokenize the text into sentences using spaCy
    and clean extra spaces or empty sentences.
    """
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 0]
    return sentences


def sentence_similarity_matrix(sentences):
    """
    Compute a cosine similarity matrix between all sentence pairs
    using TF-IDF vectorization.
    """
    vectorizer = TfidfVectorizer(stop_words='english')
    sentence_vectors = vectorizer.fit_transform(sentences)
    similarity_matrix = cosine_similarity(sentence_vectors)
    return similarity_matrix


def rank_sentences(similarity_matrix):
    """
    Rank sentences based on the sum of their similarity scores.
    Higher total similarity means the sentence is more central.
    """
    scores = np.sum(similarity_matrix, axis=1)
    return scores


def generate_summary(text, num_sentences=3):
    """
    Generate an extractive summary by ranking and selecting
    the top N sentences.
    """
    sentences = preprocess_text(text)
    if len(sentences) <= num_sentences:
        return text  # return text as-is if too short

    similarity_matrix = sentence_similarity_matrix(sentences)
    scores = rank_sentences(similarity_matrix)

    # Sort sentences by score (highest first)
    ranked_sentences = [sent for _, sent in sorted(zip(scores, sentences), reverse=True)]
    summary_sentences = ranked_sentences[:num_sentences]

    summary = " ".join(summary_sentences)
    return summary
# ✅ STEP 3: Example Input Text
sample_text = """Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by humans and animals.
Leading AI textbooks define the field as the study of intelligent agents—any system that perceives its environment and takes actions that maximize its chance of achieving its goals.
Some popular accounts use the term "artificial intelligence" to describe machines that mimic cognitive functions that humans associate with the human mind, such as learning and problem solving.
As machines become increasingly capable, tasks considered to require "intelligence" are often removed from the definition of AI, a phenomenon known as the AI effect.

"""
# ✅ STEP 4: Run the Summarizer
summary = generate_summary(sample_text, num_sentences=3)

# ✅ STEP 5: Display Results
print("=== 🧾 Original Text ===\n")
print(sample_text)
print("\n=== ✂️ Extractive Summary ===\n")
print(summary)