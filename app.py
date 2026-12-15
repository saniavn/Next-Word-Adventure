from collections import defaultdict, Counter

import nltk
from nltk.util import ngrams
from flask import Flask, request, jsonify, render_template


# Download necessary resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True

CREDIT = {
    'author': 'Saniya Vahedian Movahed',
    'affiliation': 'University of Texas at San Antonio',
    'paper_title': 'From Pre-Conceptions to Theories: How Middle School Student Ideas about Predictive Text Evolve after Interaction with a New Software Tool',
    'paper_venue': 'Extended Abstracts of the CHI Conference on Human Factors in Computing Systems (CHI EA ’25)',
    'paper_url': 'https://doi.org/10.1145/3706599.3719789',
    'github_url': '',
    'funding': '',
}


@app.context_processor
def inject_credit():
    return {'credit': CREDIT}


class NGramModel:
    """
    An n-gram model.
    """

    def __init__(self, train_text, n=2):
        self.n = n
        self.model = defaultdict(Counter)
        self.ngram_occurrences = defaultdict(lambda: defaultdict(int))
        self.create_ngram_model(train_text)

    def create_ngram_model(self, text):
        punctuation_to_keep = {'.', '!', '?'}
        words = [word for word in nltk.word_tokenize(text.lower())
                 if word.isalnum() or word in punctuation_to_keep]
        n_grams = list(ngrams(words, self.n))

        for gram in n_grams:
            self.model[gram[:-1]][gram[-1]] += 1

        for context in self.model:
            total = sum(self.model[context].values())
            for word in self.model[context]:
                self.ngram_occurrences[context][word] = self.model[context][word]
                self.model[context][word] /= total

    def predict_next_words(self, context):
        if context in self.model:
            # Most likely first (ties in alphabetical order). Punctuation (. ! ?) is
            # kept: it means "end of sentence", so the percentages add up to 100%.
            next_words = sorted(
                self.model[context].items(), key=lambda item: (-item[1], item[0])
            )
            return [
                {"word": word, "probability": prob, "count": self.ngram_occurrences[context][word]}
                for word, prob in next_words[:5]
            ]
        return []


@app.route('/')
def introduction():
    return render_template('introduction.html')


@app.route('/index', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/lesson_materials')
def lesson_materials():
    section = request.args.get('section', 'slides')
    if section not in ('pre', 'survey', 'slides'):
        section = 'slides'
    return render_template('lesson_materials.html', section=section, slide_count=17)


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    current_sentences = data.get('sentences', [])
    n = int(data.get('n', 2))
    input_sentence = data.get('input_sentence', '').strip()

    # clean up empty strings and duplicates, keeping the students' order
    # (the order matters: the model also learns which word starts the next sentence)
    all_training_sentences = list(dict.fromkeys(s for s in current_sentences if s.strip()))

    if not all_training_sentences:
        return jsonify({
            "error": "I don't have any sentences in my memory yet!",
            "explanation": "Please add some sentences in Step 2 so I can learn."
        }), 400

    # train the model
    full_text = ' '.join(all_training_sentences)
    ngram_model = NGramModel(full_text, n)

    words = nltk.word_tokenize(input_sentence.lower())

    # If the user typed fewer words than N-1, use whatever they typed.
    context_size = n - 1
    if len(words) >= context_size:
        context = tuple(words[-context_size:])
    else:
        context = tuple(words)  # Fallback for short input

    predictions = ngram_model.predict_next_words(context)

    # True when the context is the last thing in the sentences (nothing ever follows it)
    ends_sentence = not predictions and context in ngram_model.model

    return jsonify({
        "predictions": predictions,
        "explanation": f"I searched my memory and used the context '{' '.join(context)}' to guess.",
        "highlight": ' '.join(context),
        "ends_sentence": ends_sentence
    })


if __name__ == '__main__':
    app.run(debug=True, port=5003)
