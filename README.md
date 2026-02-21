 # Automatic Text Summarizer using NLP

# 1. Project Overview

The Automatic Text Summarizer is a web-based application that reduces long articles or paragraphs into shorter summaries while preserving key information. This project uses Natural Language Processing (NLP) techniques and cosine similarity to identify and extract the most important sentences.

The application is built using Python and Flask for the backend and HTML/CSS for the frontend.


# 2. Objective

The main objective of this project is to:

- Reduce long text into concise summaries
- Apply NLP techniques for text processing
- Implement cosine similarity for sentence ranking
- Provide an easy-to-use web interface for users
  

# 3. Features

- Accepts paragraph or article input
- Generates automatic summary
- Adjustable summary length
- Displays statistics:
  - Word count
  - Sentence count
  - Reading time
  - Reduction percentage
- User-friendly interface


# 4. Technologies Used

**Programming Language:**
- Python

**Libraries and Frameworks:**
- Flask
- NLTK
- scikit-learn
- NumPy

**Frontend:**
- HTML
- CSS


# 5. Project Structure
automatic-text-summarizer/
├── app.py # Flask backend server
├── main.py # NLP summarization logic
├── index.html # Frontend interface
├── README.md # Project documentation


## 6. How the System Works (Flow)

The summarization process follows these steps:

1. User enters text in the input field
2. Text is sent to the Flask backend
3. Text preprocessing is performed:
   - Tokenization
   - Removing stopwords
   - Cleaning text
4. Sentences are converted into numerical vectors
5. Cosine similarity is calculated between sentences
6. Sentences are ranked based on importance
7. Top important sentences are selected
8. Summary is generated and displayed to the user


## Learning Outcomes

- Learned NLP preprocessing techniques
- Implemented cosine similarity algorithm
- Built a Flask web application
- Integrated frontend and backend

## Future Improvements

- Add GUI interface
- Improve summarization accuracy
- Add support for PDF and document files
- Add web application version

## Author
 Karthika K

