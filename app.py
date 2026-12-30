"""
MOOD WEATHER STATION
Single-file full-stack-style academic application:
Flask REST API + HTML/CSS/JavaScript dashboard + TF-IDF + Multinomial Naive Bayes.

Install:
    py -m pip install flask scikit-learn

Run:
    py app.py

Open:
    http://127.0.0.1:5000
"""

import re
import string
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

app = Flask(__name__)

# ---------------------------------------------------------------------
# 1. LABELLED DATASET
# More than 200 examples. Each mood has examples from different contexts.
# Student-written examples are stored separately and marked as STUDENT.
# ---------------------------------------------------------------------

TRAINING_DATA = {
    "Happy": [
        "I feel happy and grateful today.",
        "Today has been a wonderful day.",
        "I am smiling because everything went well.",
        "Spending time with my family makes me happy.",
        "I love the beautiful life I have.",
        "I feel cheerful after meeting my friends.",
        "This good news made my day.",
        "I am thankful for all the blessings.",
        "My heart is full of joy.",
        "I had a lovely time with everyone.",
        "I am glad that things are getting better.",
        "The little things make me feel happy.",
        "I am enjoying this beautiful morning.",
        "I feel positive and delighted today.",
        "Everything is going great and I feel good.",
        "I passed my exam and my parents are proud of me.",
        "I got a good mark and I am very happy.",
        "My family surprised me with a lovely gift.",
        "I had a beautiful birthday celebration.",
        "I am lucky to have such good friends.",
        "The sunshine and fresh air make me smile.",
        "I am grateful for another beautiful day.",
        "I feel lucky and blessed.",
        "My favourite team won the match and I am happy.",
        "I enjoyed a delicious dinner with my family.",
        "I am smiling from ear to ear.",
        "I finally solved the problem and feel satisfied.",
        "I am pleased with my progress.",
        "Everything feels wonderful today.",
        "I feel cheerful after spending time outdoors.",
        "My friends made me laugh all evening.",
        "I received a kind message and it made me smile.",
        "I am proud of the person I am becoming.",
        "This is such a lovely and joyful moment.",
        "I feel content with my life today.",
    ],
    "Sad": [
        "I feel sad and lonely today.",
        "I miss someone who is no longer here.",
        "Nothing seems to make me happy.",
        "I feel hurt by what happened.",
        "I am crying because I feel alone.",
        "Today has been a difficult and painful day.",
        "I wish things were different.",
        "I feel disappointed and upset.",
        "I cannot stop thinking about my loss.",
        "My heart feels heavy today.",
        "I feel empty without my best friend.",
        "I am unhappy with how everything turned out.",
        "I just want to be alone and cry.",
        "I feel miserable after that bad news.",
        "I am missing the good old days.",
        "My dog died yesterday and I miss him so much.",
        "My dog has died and I feel heartbroken.",
        "My dog is dead and I cannot stop crying.",
        "My beloved puppy passed away.",
        "I lost my pet and my heart is broken.",
        "My cat died and I feel very sad.",
        "I miss my dog who passed away.",
        "My pet is no longer with me.",
        "I lost someone I love dearly.",
        "My grandfather passed away and I miss him.",
        "I feel heartbroken after the breakup.",
        "My best friend moved away and I feel lonely.",
        "I failed and I feel disappointed in myself.",
        "Nobody came to my birthday and I felt lonely.",
        "I am crying because I miss my mother.",
        "I feel terrible after losing my favourite thing.",
        "The memories make me cry.",
        "I feel down because my plans were cancelled.",
        "I am grieving and everything feels empty.",
        "I feel depressed and have no energy today.",
        "I am upset because I cannot see my family.",
        "It hurts that my friend forgot about me.",
        "I feel lonely even when people are around.",
        "I wish I could bring my pet back.",
        "I am mourning the loss of someone special.",
    ],
    "Angry": [
        "I am extremely angry about this unfair decision.",
        "This situation makes me furious.",
        "I cannot tolerate this disrespect.",
        "I am frustrated with their behaviour.",
        "Stop blaming me for everything.",
        "I hate being treated so badly.",
        "That rude comment made me angry.",
        "I am annoyed by all these interruptions.",
        "This is completely unacceptable.",
        "I am fed up with these excuses.",
        "Their careless actions made me furious.",
        "I want to shout because this is so unfair.",
        "I am irritated with this constant noise.",
        "Nobody listens and it makes me angry.",
        "I am upset because they broke their promise.",
        "I am furious that they lied to me.",
        "I cannot stand this irritating behaviour.",
        "This injustice makes my blood boil.",
        "I am mad because someone damaged my project.",
        "I hate it when people waste my time.",
        "I am annoyed with this stupid argument.",
        "They cheated me and I am furious.",
        "I am angry about the way he spoke to me.",
        "I am losing my patience with these problems.",
        "This is frustrating and totally unfair.",
        "I shouted because I was so angry.",
        "I am irritated by the rude attitude.",
        "I feel rage when people disrespect my family.",
        "I am angry that nobody followed the rules.",
        "I am sick of hearing the same lies.",
        "That selfish action made me furious.",
        "I am upset and angry about this mistake.",
        "I want them to stop bothering me.",
        "I am annoyed that they ignored my warning.",
        "This careless work makes me very angry.",
    ],
    "Excited": [
        "I finally achieved my dream and I am thrilled.",
        "I cannot wait for my upcoming vacation.",
        "I am excited about the big celebration.",
        "We are going on an amazing adventure.",
        "I got selected for my dream job.",
        "This is the best surprise ever.",
        "I am eagerly waiting for the concert.",
        "I feel energetic about the new opportunity.",
        "Tomorrow is going to be an amazing day of fun.",
        "I am thrilled to meet my favourite actor.",
        "I cannot contain my excitement.",
        "We won the match and I am celebrating.",
        "I am looking forward to the festival.",
        "This achievement makes me feel amazing.",
        "I am so enthusiastic about this project.",
        "I got tickets for the concert and I am excited.",
        "I am going to travel abroad next week.",
        "My favourite movie is releasing tomorrow.",
        "I cannot wait to start my new adventure.",
        "I am thrilled about my graduation ceremony.",
        "We are planning a surprise party.",
        "I am excited to meet my online friends.",
        "I got an opportunity to work on an amazing project.",
        "The countdown to my holiday has started.",
        "I am so excited about the new car.",
        "I am looking forward to my first flight.",
        "I got promoted and I want to celebrate.",
        "The event is going to be fantastic.",
        "I am bursting with excitement for the trip.",
        "I cannot wait to see the fireworks.",
        "I am excited to learn something new.",
        "Our team reached the final and we are celebrating.",
        "I am thrilled that my dream is coming true.",
        "This is going to be an unforgettable experience.",
        "I am eagerly waiting for tomorrow's celebration.",
    ],
    "Calm": [
        "I feel peaceful while listening to soft music.",
        "I am relaxed and comfortable at home.",
        "The gentle rain makes me feel calm.",
        "I enjoy sitting quietly in the garden.",
        "I feel balanced and at ease.",
        "A slow walk helps me relax.",
        "Everything is quiet and peaceful.",
        "I am taking a deep breath and relaxing.",
        "I feel calm beside the ocean.",
        "Meditation gives me a peaceful mind.",
        "I am enjoying this quiet moment.",
        "There is no rush and I feel comfortable.",
        "I feel rested after a good sleep.",
        "The cool breeze makes me feel relaxed.",
        "I am peacefully reading my favourite book.",
        "I enjoy the silence of the early morning.",
        "I feel relaxed after yoga.",
        "Sitting near the lake gives me peace.",
        "I am comfortable with the way things are.",
        "I feel quiet and settled inside.",
        "A cup of tea helps me unwind.",
        "I am enjoying a slow and peaceful day.",
        "I feel serene watching the sunset.",
        "My mind is clear and peaceful.",
        "I am breathing slowly and letting go.",
        "The soft music makes me feel at ease.",
        "I am resting peacefully in my room.",
        "I feel composed and relaxed.",
        "I enjoy spending a quiet evening alone.",
        "The gentle breeze makes me feel peaceful.",
        "I am sitting quietly without any worries.",
        "I feel safe, steady and comfortable.",
        "I am having a calm day at home.",
        "Everything is still and I feel relaxed.",
        "I feel peaceful after finishing my meditation.",
    ],
    "Bored": [
        "I am bored and have nothing to do.",
        "This day feels so dull.",
        "I am tired of doing the same thing.",
        "There is nothing interesting happening.",
        "I keep watching the clock because I am bored.",
        "This lecture is very boring.",
        "I have no idea how to spend my time.",
        "Everything feels repetitive and uninteresting.",
        "I am getting bored at home.",
        "I wish something interesting would happen.",
        "This activity is not entertaining at all.",
        "I feel uninterested in everything today.",
        "Time is passing very slowly.",
        "I am scrolling without finding anything fun.",
        "There is nothing exciting to do right now.",
        "I am bored sitting alone in my room.",
        "This movie is so dull that I might sleep.",
        "I have watched everything and feel bored.",
        "The meeting is long and uninteresting.",
        "I am tired of this same routine every day.",
        "Nothing catches my attention today.",
        "I am just staring at the wall.",
        "This class is not interesting to me.",
        "I have no plans and I feel bored.",
        "The weekend feels slow and empty.",
        "I am waiting with nothing to do.",
        "This game is repetitive and boring.",
        "I feel sleepy because this is so dull.",
        "I cannot find anything entertaining.",
        "I am bored of doing homework all day.",
        "Every day feels exactly the same.",
        "I am not interested in this conversation.",
        "I keep switching channels because nothing is fun.",
        "This task is monotonous and tiring.",
        "I wish I had something fun to do.",
    ],
    "Fearful": [
        "I am worried about tomorrow's exam.",
        "I am afraid I might fail my examination.",
        "I feel nervous about the result.",
        "I am scared about what will happen tomorrow.",
        "I keep worrying about my upcoming test.",
        "I am anxious because I am not prepared for the exam.",
        "What if I make a mistake during the interview?",
        "I feel frightened about the uncertain future.",
        "I am terrified of losing someone I love.",
        "I cannot sleep because I am worried.",
        "I feel nervous before speaking on stage.",
        "I am scared that something bad might happen.",
        "I am concerned about my exam tomorrow.",
        "My heart is racing because I feel anxious.",
        "I am afraid of the difficult situation ahead.",
        "I am worried that I will not pass my exam.",
        "The thought of tomorrow's examination makes me nervous.",
        "I fear that I may disappoint my parents.",
        "I am stressed and worried about my upcoming exam.",
        "I feel uneasy because I do not know what comes next.",
        "I am afraid to go outside alone at night.",
        "I am scared of the dark.",
        "I am nervous about my job interview tomorrow.",
        "I am worried about my health report.",
        "I fear that I might lose my job.",
        "I am anxious while waiting for the results.",
        "I feel unsafe walking alone.",
        "I am frightened by the strange noise outside.",
        "I am panicking because I cannot find my passport.",
        "I am worried about my family's safety.",
        "I am afraid I will make a terrible mistake.",
        "I feel tense before the important presentation.",
        "I am nervous because I have not studied enough.",
        "I am scared that I will be rejected.",
        "I keep thinking about all the things that could go wrong.",
        "I am worried about tomorrow and cannot relax.",
        "I feel anxious about what people will think of me.",
        "I am afraid of failing this difficult test.",
        "I feel frightened and uncertain about the future.",
        "I am worried because I do not know the answer.",
    ],
}

# These examples are separately identified as student-written examples.
STUDENT_DATA = {
    "Happy": [
        "I am happy that my friends visited me.",
        "I feel joyful after completing my work.",
        "I am grateful for this lovely evening.",
    ],
    "Sad": [
        "I feel down because my friend moved away.",
        "I am sad that my plans got cancelled.",
        "I feel lonely when nobody talks to me.",
    ],
    "Angry": [
        "I am angry because they ignored my request.",
        "This unfair treatment makes me furious.",
        "I am irritated by their careless words.",
    ],
    "Excited": [
        "I am excited to start my new course.",
        "I cannot wait to celebrate my success.",
        "I am thrilled about the trip next week.",
    ],
    "Calm": [
        "I feel relaxed while watching the sunset.",
        "I am peaceful after my morning meditation.",
        "I enjoy a quiet evening with music.",
    ],
    "Bored": [
        "I am bored because there is no activity.",
        "This routine is getting very dull.",
        "I have nothing interesting to do today.",
    ],
    "Fearful": [
        "I am worried about tomorrow's exam.",
        "I feel anxious about my interview result.",
        "I am scared that I might fail the test.",
    ],
}

MOOD_INFO = {
    "Happy": {
        "weather": "Sunny", "emoji": "☀️", "color": "happy",
        "description": "Warm, cheerful energy radiating through your words like a clear sunlit afternoon.",
        "sample": "I am grateful for this beautiful day."
    },
    "Sad": {
        "weather": "Rainy", "emoji": "🌧️", "color": "sad",
        "description": "Reflective and heavy-hearted tones, similar to steady rain against a quiet window.",
        "sample": "I miss my dog who passed away."
    },
    "Angry": {
        "weather": "Thunderstorm", "emoji": "⛈️", "color": "angry",
        "description": "Sharp frustration and intense tension building like rolling thunderclouds.",
        "sample": "I am furious about this unfair decision."
    },
    "Excited": {
        "weather": "Bright Sunny", "emoji": "🌈", "color": "excited",
        "description": "High-spirited enthusiasm and anticipation bursting forward like sunlight after rain.",
        "sample": "I cannot wait for my dream vacation."
    },
    "Calm": {
        "weather": "Partly Cloudy", "emoji": "🌤️", "color": "calm",
        "description": "Balanced, peaceful clarity with unhurried phrasing like a soft breezy sky.",
        "sample": "I feel peaceful listening to soft music."
    },
    "Bored": {
        "weather": "Foggy", "emoji": "🌫️", "color": "bored",
        "description": "Low energy and disengaged detachment drifting softly like thick morning haze.",
        "sample": "I am bored sitting alone with nothing to do."
    },
    "Fearful": {
        "weather": "Stormy", "emoji": "🌩️", "color": "fearful",
        "description": "Apprehension, worry and unease, like approaching storm winds.",
        "sample": "I am worried about tomorrow's exam."
    },
}

def clean_text(text):
    """Lowercase, expand common contractions, remove punctuation and normalize spaces."""
    text = text.lower()
    replacements = {
        "can't": "cannot", "won't": "will not", "don't": "do not",
        "didn't": "did not", "isn't": "is not", "i'm": "i am",
        "it's": "it is", " i've": " i have", "i've": "i have",
        "doesn't": "does not", "wasn't": "was not", "couldn't": "could not",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    return re.findall(r"[a-z]+", clean_text(text))

def make_dataset():
    texts, labels, origins = [], [], []
    for mood, rows in TRAINING_DATA.items():
        for sentence in rows:
            texts.append(sentence)
            labels.append(mood)
            origins.append("Original")
    for mood, rows in STUDENT_DATA.items():
        for sentence in rows:
            texts.append(sentence)
            labels.append(mood)
            origins.append("Student")
    return texts, labels, origins

def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            tokenizer=tokenize,
            token_pattern=None,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1
        )),
        ("classifier", MultinomialNB(alpha=0.12))
    ])

ALL_TEXTS, ALL_LABELS, ALL_ORIGINS = make_dataset()
X_TRAIN, X_TEST, Y_TRAIN, Y_TEST = train_test_split(
    ALL_TEXTS, ALL_LABELS, test_size=0.20, random_state=42, stratify=ALL_LABELS
)

evaluation_model = make_model()
evaluation_model.fit(X_TRAIN, Y_TRAIN)
TEST_PREDICTIONS = evaluation_model.predict(X_TEST)
TEST_ACCURACY = accuracy_score(Y_TEST, TEST_PREDICTIONS)
PRECISION, RECALL, F1, _ = precision_recall_fscore_support(
    Y_TEST, TEST_PREDICTIONS, average="macro", zero_division=0
)
MOOD_ORDER = ["Happy", "Sad", "Angry", "Excited", "Calm", "Bored", "Fearful"]
CONFUSION = confusion_matrix(Y_TEST, TEST_PREDICTIONS, labels=MOOD_ORDER)
REPORT = classification_report(
    Y_TEST, TEST_PREDICTIONS, labels=MOOD_ORDER, zero_division=0, output_dict=True
)

# Final classifier is trained on all rows after the held-out evaluation.
model = make_model()
model.fit(ALL_TEXTS, ALL_LABELS)

print("\n========== MOOD WEATHER STATION MODEL ==========")
print("Dataset rows:", len(ALL_TEXTS))
print("Original rows:", sum(x == "Original" for x in ALL_ORIGINS))
print("Student-written rows:", sum(x == "Student" for x in ALL_ORIGINS))
print("Training split:", len(X_TRAIN), "| Held-out test split:", len(X_TEST))
print("Accuracy: {:.1f}%".format(TEST_ACCURACY * 100))
print("Macro precision: {:.1f}%".format(PRECISION * 100))
print("Macro recall: {:.1f}%".format(RECALL * 100))
print("Macro F1-score: {:.1f}%".format(F1 * 100))
print("\nDetailed test report:\n")
print(classification_report(Y_TEST, TEST_PREDICTIONS, zero_division=0))
print("Model trained. Open http://127.0.0.1:5000\n")

def contributing_terms(sentence, predicted_mood, limit=6):
    """Rank observed input terms by their TF-IDF-weighted class log likelihood."""
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    row = vectorizer.transform([sentence]).tocsr()
    feature_names = vectorizer.get_feature_names_out()
    class_index = list(classifier.classes_).index(predicted_mood)
    scores = []
    for index, value in zip(row.indices, row.data):
        term = feature_names[index]
        # Use the learned class likelihood, not a hand-written mood keyword rule.
        score = float(value * classifier.feature_log_prob_[class_index, index])
        if term.isalpha() or " " in term:
            scores.append((score, term))
    scores.sort(reverse=True)
    result, used = [], set()
    for score, term in scores:
        if term not in used:
            result.append({"term": term, "score": round(max(0.01, abs(score)), 3)})
            used.add(term)
        if len(result) >= limit:
            break
    return result

def predict_sentence(sentence):
    probabilities = model.predict_proba([sentence])[0]
    classifier = model.named_steps["classifier"]
    best = int(probabilities.argmax())
    mood = str(classifier.classes_[best])
    info = MOOD_INFO[mood]
    return {
        "mood": mood,
        "weather": info["weather"],
        "emoji": info["emoji"],
        "description": info["description"],
        "confidence": round(float(probabilities[best]) * 100, 1),
        "probabilities": {
            str(label): round(float(prob), 4)
            for label, prob in zip(classifier.classes_, probabilities)
        },
        "contributing_terms": contributing_terms(sentence, mood),
        "analyzed_at": datetime.now().strftime("%I:%M:%S %p"),
    }

# ---------------------------------------------------------------------
# 2. REST API
# ---------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "TF-IDF + Multinomial Naive Bayes",
        "dataset_rows": len(ALL_TEXTS)
    })

@app.route("/analyze", methods=["POST"])
def analyze_api():
    body = request.get_json(silent=True) or {}
    sentence = body.get("text", "")
    if not isinstance(sentence, str) or not sentence.strip():
        return jsonify({"error": "Please enter a sentence before analyzing."}), 400
    sentence = sentence.strip()
    if len(sentence) > 500:
        return jsonify({"error": "Sentence must be 500 characters or fewer."}), 400
    if not tokenize(sentence):
        return jsonify({"error": "Please enter a valid English sentence."}), 400
    return jsonify(predict_sentence(sentence))

@app.route("/metrics", methods=["GET"])
def metrics_api():
    return jsonify({
        "dataset_rows": len(ALL_TEXTS),
        "original_rows": sum(x == "Original" for x in ALL_ORIGINS),
        "student_rows": sum(x == "Student" for x in ALL_ORIGINS),
        "train_rows": len(X_TRAIN),
        "test_rows": len(X_TEST),
        "accuracy": round(TEST_ACCURACY * 100, 1),
        "precision": round(PRECISION * 100, 1),
        "recall": round(RECALL * 100, 1),
        "f1": round(F1 * 100, 1),
        "labels": MOOD_ORDER,
        "confusion_matrix": CONFUSION.tolist(),
    })

# ---------------------------------------------------------------------
# 3. FRONTEND - one-page responsive dashboard
# ---------------------------------------------------------------------

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Mood Weather Station | AI Mood Analyzer</title>
<style>
:root{--ink:#171c32;--muted:#697187;--purple:#6538ed;--line:#e8eaf3;--surface:#fff;--bg:#f5f5fc}
*{box-sizing:border-box;scroll-behavior:smooth}
body{margin:0;background:var(--bg);font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink)}
button,textarea{font:inherit}
nav{height:60px;background:#ffffffed;border-bottom:1px solid #e9eaf1;display:flex;align-items:center;justify-content:space-between;padding:0 3.5%;position:sticky;top:0;z-index:5;backdrop-filter:blur(12px)}
.brand{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:750;white-space:nowrap}
.logo{width:34px;height:34px;border-radius:10px;background:linear-gradient(135deg,#8838f5,#4b35e9);color:white;display:grid;place-items:center;font-size:19px}
.navlinks{display:flex;gap:27px;align-items:center}.navlinks a{font-size:14px;color:#51596c;text-decoration:none}.navlinks a:hover{color:var(--purple)}
.btn{border:0;border-radius:10px;padding:11px 17px;background:linear-gradient(100deg,#5747ed,#7628e9);color:#fff;font-weight:650;cursor:pointer;box-shadow:0 5px 14px #6742e72a}
.btn:disabled{opacity:.65;cursor:wait}.outline{border:1px solid #e0e3ed;border-radius:10px;background:white;color:#4d566b;padding:10px 15px;cursor:pointer}
.hero{min-height:270px;padding:55px 16px 38px;text-align:center;background:linear-gradient(180deg,#e7f1ff 0%,#f4f4fc 90%);position:relative;overflow:hidden}
.hero:before{content:"";position:absolute;inset:0;background:radial-gradient(ellipse at 20% 20%,#fff9 0,transparent 35%),radial-gradient(ellipse at 80% 20%,#cfe4ff80 0,transparent 35%);pointer-events:none}
.hero>*{position:relative}.hero h1{font-size:clamp(34px,4.4vw,48px);line-height:1.13;letter-spacing:-1.8px;margin:0 0 17px;font-weight:800}.hero p{font-size:17px;line-height:1.6;color:#5d687c;margin:0}
.wrap{max-width:1200px;margin:0 auto;padding:0 18px}
.analyzer{display:grid;grid-template-columns:1fr 1fr;gap:22px;margin-top:-2px;padding-top:20px}
.panel{background:white;border:1px solid var(--line);border-radius:17px;padding:27px;box-shadow:0 9px 30px #25305c08;min-width:0}
.panel h2{font-size:21px;margin:0 0 16px;letter-spacing:-.5px}
.input-head{display:flex;justify-content:space-between;align-items:center;gap:10px}
.counter{font-size:12px;color:#7d8496}
textarea{width:100%;height:134px;border:1px solid #dfe3ec;border-radius:13px;padding:16px;font-size:15px;line-height:1.65;resize:vertical;outline:none;color:#283149;background:#fff}
textarea:focus{border-color:#9276f0;box-shadow:0 0 0 3px #7749ed16}
.controls{display:flex;align-items:center;gap:10px;margin-top:16px;flex-wrap:wrap}.keyboard{font-size:11px;color:#9aa0af;margin-left:auto}
.error{color:#b72e4d;font-size:13px;margin-top:12px;min-height:18px}
.result{background:#fffdf0;border-color:#f1e6b7;min-height:340px}
.result-top{display:flex;align-items:center;gap:15px}
.weather-icon{width:76px;height:76px;border-radius:17px;background:white;border:1px solid #f2eddb;display:grid;place-items:center;font-size:43px;box-shadow:0 4px 12px #8a7b3210;flex-shrink:0}
.kicker{font-size:12px;color:#87633b;margin-bottom:4px}.moodname{font-size:29px;font-weight:800;line-height:1.1}.condition{font-size:14px;color:#535c70;margin-top:5px}
.confbox{margin-left:auto;text-align:right;white-space:nowrap}.confbox span{font-size:12px;color:#697187;display:block}.confbox strong{font-size:27px;color:#9a4e17}
.progress{height:7px;border-radius:8px;background:#eee7d1;margin:20px 0 17px;overflow:hidden}.progress span{display:block;height:100%;width:0;background:#d77b20;border-radius:8px;transition:width .6s}
.desc{font-size:14px;line-height:1.65;color:#596174}
.result-divider{height:1px;background:#e9e2c9;margin:19px 0}
.analyzed{font-size:12px;color:#697187;margin-bottom:7px}.sentence-view{font-size:15px;line-height:1.8;color:#343b4e}.marked{background:#fff0bd;border-bottom:2px solid #dc8a27;border-radius:3px;padding:1px 3px}
.smallnote{font-size:11px;color:#7c8292;line-height:1.6;margin-top:8px}
.term-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px 20px;margin-top:13px}
.term{font-size:12px}.term-line{display:flex;justify-content:space-between;gap:8px}.termbar{height:5px;background:#eee8d9;border-radius:5px;margin-top:5px;overflow:hidden}.termbar i{height:100%;display:block;background:#d7822d;border-radius:5px}
.empty{min-height:275px;display:grid;place-content:center;text-align:center;color:#82899b}.empty .cloud{font-size:54px}.empty strong{font-size:18px;color:#333b51;margin:10px 0 4px}.empty span{font-size:13px}
.section{padding:50px 0 10px}.section-title{font-size:26px;letter-spacing:-.7px;margin:0 0 8px}.section-sub{font-size:15px;line-height:1.6;color:#667086;margin:0 0 23px;max-width:750px}
.mood-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.mood-card{border-radius:14px;padding:19px;border:1px solid var(--tile-border);background:var(--tile-bg);min-height:174px;cursor:pointer;transition:transform .18s,box-shadow .18s}
.mood-card:hover{transform:translateY(-3px);box-shadow:0 10px 24px #27304a10}
.mood-card.active{outline:2px solid #e5a63c;outline-offset:2px}
.mood-card .top{display:flex;align-items:center;justify-content:space-between}.mood-card h3{font-size:16px;margin:0}.mood-card .icon{font-size:28px}.mood-card .weather{font-size:12px;color:var(--tile-ink);margin-top:3px}
.mood-card p{font-size:13px;line-height:1.55;color:#586174;margin:12px 0}.mood-card small{font-size:11px;color:var(--tile-ink)}
.history-panel,.model-panel{background:white;border:1px solid var(--line);border-radius:17px;padding:27px;box-shadow:0 8px 25px #26304b08}
.history-head{display:flex;justify-content:space-between;align-items:center;gap:12px}.history-head h2{font-size:21px;margin:0}.history-empty{text-align:center;padding:38px 10px;color:#82899b;font-size:13px}.history-empty .clock{font-size:28px}
.history-row{display:grid;grid-template-columns:1fr auto;gap:10px;padding:13px 0;border-top:1px solid #eff0f5;font-size:13px}.history-row p{margin:0;color:#596174;line-height:1.5}.history-row b{color:#292f43}.history-row small{color:#8a91a2}
.model-panel{margin-bottom:50px}.tabs{display:flex;gap:5px;background:#f2f3f8;padding:4px;border-radius:10px}.tabs button{border:0;background:transparent;padding:8px 11px;border-radius:8px;color:#687084;font-size:12px;cursor:pointer}.tabs button.active{background:white;color:#333b51;box-shadow:0 1px 5px #17204418}
.model-top{display:flex;justify-content:space-between;align-items:end;gap:18px;border-bottom:1px solid #eceef4;padding-bottom:18px}.model-top p{font-size:13px;color:#687084;max-width:690px;line-height:1.6;margin:8px 0 0}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;padding:24px 0;border-bottom:1px solid #eceef4}.step b{font-size:13px;color:#583ed0}.step p{font-size:13px;color:#626b7e;line-height:1.6;margin:9px 0 0}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;padding-top:22px}.metric small{font-size:12px;color:#737c90}.metric strong{display:block;font-size:25px;margin:5px 0}.metric span{font-size:11px;color:#9299a8}
.detail-panel{padding:18px 0;color:#667086;font-size:13px;line-height:1.6}.matrix{border-collapse:collapse;width:100%;font-size:12px;margin-top:12px}.matrix th,.matrix td{border:1px solid #e5e7ef;padding:7px;text-align:center}.matrix th{background:#f4f4fa}
footer{text-align:center;padding:23px;color:#9298a8;font-size:12px}
@media(max-width:850px){.analyzer{grid-template-columns:1fr}.mood-grid{grid-template-columns:repeat(2,1fr)}.steps{grid-template-columns:repeat(2,1fr)}.navlinks{gap:13px}.navlinks a{font-size:12px}.confbox strong{font-size:22px}}
@media(max-width:560px){nav{padding:0 12px}.brand{font-size:14px}.navlinks{display:none}.hero{padding:43px 16px 32px}.hero p{font-size:14px}.panel{padding:19px}.result-top{gap:10px}.weather-icon{width:60px;height:60px;font-size:34px}.moodname{font-size:24px}.confbox strong{font-size:19px}.mood-grid{grid-template-columns:1fr 1fr;gap:9px}.mood-card{padding:13px;min-height:180px}.mood-card p{font-size:12px}.model-top{display:block}.tabs{margin-top:15px;width:max-content;max-width:100%}.metrics{grid-template-columns:repeat(2,1fr)}.steps{gap:12px}.keyboard{margin-left:0}}
</style>
</head>
<body>
<nav>
 <div class="brand"><span class="logo">☼</span> Mood Weather Station</div>
 <div class="navlinks"><a href="#analyzer">Analyzer</a><a href="#guide">Mood Guide</a><a href="#history">History</a><a href="#model">Model Info</a></div>
 <button class="btn" onclick="loadExample()">Try Example</button>
</nav>
<section class="hero">
 <h1>Discover the weather<br>inside your words.</h1>
 <p>Enter an ordinary English sentence to classify its emotional mood using a<br> trained TF-IDF and Multinomial Naive Bayes model.</p>
</section>
<main>
 <div class="wrap analyzer" id="analyzer">
  <section class="panel">
   <div class="input-head"><h2>How are you feeling today?</h2><span class="counter" id="counter">0/500</span></div>
   <textarea id="sentence" maxlength="500" placeholder="Type your sentence here..."></textarea>
   <div class="controls">
    <button class="btn" id="analyzeBtn" onclick="analyzeMood()">➤ &nbsp;Analyze Mood</button>
    <button class="outline" onclick="clearInput()">↻ &nbsp;Clear</button>
    <span class="keyboard">⌘ Press Ctrl+Enter to analyze</span>
   </div>
   <div class="error" id="error"></div>
  </section>
  <section class="panel result" id="result">
   <div class="empty" id="empty"><div class="cloud">🌤️</div><strong>Your forecast is waiting</strong><span>Enter a sentence to discover its emotional weather.</span></div>
   <div id="forecast" style="display:none">
    <div class="result-top">
     <div class="weather-icon" id="resultIcon">☀️</div>
     <div><div class="kicker">Predicted Forecast</div><div class="moodname" id="resultMood">Happy</div><div class="condition" id="resultWeather">Sunny Weather</div></div>
     <div class="confbox"><span>Model confidence</span><strong id="confidence">0.0%</strong></div>
    </div>
    <div class="progress"><span id="confidenceBar"></span></div>
    <div class="desc" id="resultDescription"></div>
    <div class="result-divider"></div>
    <div class="analyzed">Analyzed sentence with contributing terms</div>
    <div class="sentence-view" id="sentenceView"></div>
    <div class="smallnote" id="contributionNote"></div>
    <div class="result-divider"></div>
    <div class="input-head"><b style="font-size:12px">Key contributing words</b><span class="counter">TF-IDF × class log-likelihood</span></div>
    <div class="term-grid" id="termGrid"></div>
   </div>
  </section>
 </div>

 <section class="wrap section" id="guide">
  <h2 class="section-title">Seven Moods, Seven Weather Conditions</h2>
  <p class="section-sub">Every sentence is mapped by our Multinomial Naive Bayes classifier into one of seven emotional weather states. Click any mood to test a sample sentence.</p>
  <div class="mood-grid" id="moodGrid"></div>
 </section>

 <section class="wrap section" id="history">
  <div class="history-panel">
   <div class="history-head"><div><h2>Session Analysis History</h2><p class="section-sub" style="margin:5px 0 0">Your recent predictions for this browser session will appear here.</p></div><button class="outline" onclick="clearHistory()">Clear history</button></div>
   <div id="historyList" class="history-empty"><div class="clock">◷</div><b style="display:block;color:#555d70;margin:8px">No predictions yet</b>Analyze a sentence above to build a comparison log of moods and confidence scores.</div>
  </div>
 </section>

 <section class="wrap section" id="model">
  <div class="model-panel">
   <div class="model-top">
    <div><h2 class="section-title">How the Model Works</h2><p>Predictions are computed live by the Python backend using a machine learning text-classification pipeline — no external LLM APIs and no hardcoded demo answers.</p></div>
    <div class="tabs"><button class="active" onclick="showTab('pipeline',this)">Pipeline</button><button onclick="showTab('metrics',this)">Test Metrics</button><button onclick="showTab('matrix',this)">Confusion Matrix</button></div>
   </div>
   <div id="pipelineTab">
    <div class="steps">
     <div class="step"><b>01. Preprocessing</b><p>Converts text to lowercase, expands common contractions, removes punctuation and tokenizes the sentence while preserving important negation words.</p></div>
     <div class="step"><b>02. TF-IDF Extraction</b><p>Builds a vocabulary from training sentences and weights individual terms and two-word phrases using term frequency and inverse document frequency.</p></div>
     <div class="step"><b>03. Multinomial NB</b><p>Learns class priors and smoothed word likelihoods from labelled examples across all seven emotional weather categories.</p></div>
     <div class="step"><b>04. Evaluation Split</b><p>Evaluates on a stratified held-out 20% test split. Test rows are not used to fit the evaluation model.</p></div>
    </div>
    <div class="metrics" id="metricCards"></div>
   </div>
   <div id="metricsTab" class="detail-panel" style="display:none"></div>
   <div id="matrixTab" class="detail-panel" style="display:none"></div>
  </div>
 </section>
</main>
<footer>MOOD WEATHER STATION · Academic Machine Learning Project · TF-IDF + Multinomial Naive Bayes</footer>

<script>
const moodInfo = [
 {mood:'Happy',weather:'Sunny',emoji:'☀️',cls:'happy',desc:'Warm, cheerful energy radiating through your words like a clear sunlit afternoon.',sample:'I am grateful for this beautiful day.'},
 {mood:'Sad',weather:'Rainy',emoji:'🌧️',cls:'sad',desc:'Reflective and heavy-hearted tones, similar to steady rain against a quiet window.',sample:'My dog died yesterday and I miss him so much.'},
 {mood:'Angry',weather:'Thunderstorm',emoji:'⛈️',cls:'angry',desc:'Sharp frustration and intense tension building like rolling thunderclouds.',sample:'I am furious about this unfair decision.'},
 {mood:'Excited',weather:'Bright Sunny',emoji:'🌈',cls:'excited',desc:'High-spirited enthusiasm and anticipation bursting forward like sunlight after rain.',sample:'I cannot wait for my dream vacation.'},
 {mood:'Calm',weather:'Partly Cloudy',emoji:'🌤️',cls:'calm',desc:'Balanced, peaceful clarity with unhurried phrasing like a soft breezy sky.',sample:'I feel peaceful listening to soft music.'},
 {mood:'Bored',weather:'Foggy',emoji:'🌫️',cls:'bored',desc:'Low energy and disengaged detachment drifting softly like thick morning haze.',sample:'I am bored sitting alone with nothing to do.'},
 {mood:'Fearful',weather:'Stormy',emoji:'🌩️',cls:'fearful',desc:'Apprehension, worry and unease, like approaching storm winds.',sample:'I am worried about tomorrow exam.'}
];
let historyRows=[];
const sentence=document.getElementById('sentence');
sentence.addEventListener('input',()=>document.getElementById('counter').textContent=sentence.value.length+'/500');
sentence.addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter')analyzeMood()});

function renderMoodCards(){
 document.getElementById('moodGrid').innerHTML=moodInfo.map(m=>`
 <article class="mood-card ${m.cls}" style="--tile-bg:${tileBg(m.cls)};--tile-border:${tileBorder(m.cls)};--tile-ink:${tileInk(m.cls)}" onclick="useSample('${m.mood}')">
  <div class="top"><h3>${m.mood}</h3><span class="icon">${m.emoji}</span></div>
  <div class="weather">${m.weather}</div><p>${m.desc}</p><small>Try sample sentence →</small>
 </article>`).join('');
}
function tileBg(c){return {happy:'#fffdf0',sad:'#f0f5ff',angry:'#fff2f2',excited:'#f6f1ff',calm:'#effaff',bored:'#f7f8fa',fearful:'#f0f1ff'}[c]}
function tileBorder(c){return {happy:'#efdfaa',sad:'#cdddf3',angry:'#f1cece',excited:'#ded0f5',calm:'#c9e6ed',bored:'#dce0e7',fearful:'#d5d5ef'}[c]}
function tileInk(c){return {happy:'#92611f',sad:'#5754a2',angry:'#a34646',excited:'#7740a7',calm:'#3c7891',bored:'#6c7381',fearful:'#55519c'}[c]}
function useSample(mood){const m=moodInfo.find(x=>x.mood===mood);sentence.value=m.sample;document.getElementById('counter').textContent=sentence.value.length+'/500';document.getElementById('analyzer').scrollIntoView({behavior:'smooth'});analyzeMood()}
function loadExample(){useSample('Happy')}
function clearInput(){sentence.value='';document.getElementById('counter').textContent='0/500';document.getElementById('error').textContent='';sentence.focus()}
function highlightSentence(text,terms){
 const escaped=text.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
 const words=(terms||[]).map(x=>x.term).filter(x=>x && x.length>2).sort((a,b)=>b.length-a.length);
 if(!words.length)return escaped;
 const pattern=new RegExp('('+words.map(w=>w.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|')+')','gi');
 return escaped.replace(pattern,'<mark class="marked">$1</mark>');
}
async function analyzeMood(){
 const text=sentence.value.trim(),err=document.getElementById('error'),btn=document.getElementById('analyzeBtn');
 err.textContent='';if(!text){err.textContent='Please enter a sentence first.';return}
 btn.disabled=true;btn.textContent='Analyzing...';
 try{
  const res=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
  const data=await res.json();if(!res.ok)throw new Error(data.error||'Unable to analyze sentence.');
  document.getElementById('empty').style.display='none';document.getElementById('forecast').style.display='block';
  document.getElementById('resultIcon').textContent=data.emoji;
  document.getElementById('resultMood').textContent=data.mood;
  document.getElementById('resultWeather').textContent=data.weather+' Weather';
  document.getElementById('confidence').textContent=data.confidence.toFixed(1)+'%';
  document.getElementById('confidenceBar').style.width=data.confidence+'%';
  document.getElementById('resultDescription').textContent=data.description;
  document.getElementById('sentenceView').innerHTML='“'+highlightSentence(text,data.contributing_terms)+'”';
  document.getElementById('contributionNote').textContent='Words ranked using the trained classifier’s TF-IDF features and class likelihoods.';
  document.getElementById('termGrid').innerHTML=(data.contributing_terms||[]).map(x=>`<div class="term"><div class="term-line"><span>${x.term}</span><span>+${x.score.toFixed(2)}</span></div><div class="termbar"><i style="width:${Math.min(100,x.score*100)}%"></i></div></div>`).join('');
  historyRows.unshift({text,mood:data.mood,weather:data.weather,confidence:data.confidence,time:data.analyzed_at});
  renderHistory();
 }catch(e){err.textContent=e.message}
 finally{btn.disabled=false;btn.textContent='➤  Analyze Mood'}
}
function renderHistory(){
 const box=document.getElementById('historyList');
 if(!historyRows.length){box.className='history-empty';box.innerHTML='<div class="clock">◷</div><b style="display:block;color:#555d70;margin:8px">No predictions yet</b>Analyze a sentence above to build a comparison log of moods and confidence scores.';return}
 box.className='';box.innerHTML=historyRows.map(x=>`<div class="history-row"><div><p>${escapeHtml(x.text)}</p><small>${x.time}</small></div><div style="text-align:right"><b>${x.mood}</b><br><small>${x.weather} · ${x.confidence}%</small></div></div>`).join('');
}
function escapeHtml(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function clearHistory(){historyRows=[];renderHistory()}
function showTab(which,button){
 document.querySelectorAll('.tabs button').forEach(b=>b.classList.remove('active'));button.classList.add('active');
 ['pipeline','metrics','matrix'].forEach(t=>document.getElementById(t+'Tab').style.display=t===which?'block':'none');
}
async function loadMetrics(){
 try{
  const r=await fetch('/metrics'),m=await r.json();
  document.getElementById('metricCards').innerHTML=[
   ['Training dataset',m.dataset_rows,m.original_rows+' original · '+m.student_rows+' student'],
   ['Held-out accuracy',m.accuracy+'%',m.test_rows+' unseen test rows'],
   ['Macro precision',m.precision+'%','Held-out test split'],
   ['Macro F1-score',m.f1+'%','Held-out test split']
  ].map(x=>`<div class="metric"><small>${x[0]}</small><strong>${x[1]}</strong><span>${x[2]}</span></div>`).join('');
  document.getElementById('metricsTab').innerHTML=`<b>Held-out test metrics</b><p>Accuracy: ${m.accuracy}% · Macro precision: ${m.precision}% · Macro recall: ${m.recall}% · Macro F1-score: ${m.f1}%</p><p>Dataset: ${m.dataset_rows} rows (${m.original_rows} original and ${m.student_rows} student-written). The evaluation model was trained on ${m.train_rows} rows and tested on ${m.test_rows} held-out rows.</p>`;
  document.getElementById('matrixTab').innerHTML='<b>Confusion Matrix</b><p>Rows represent actual labels; columns represent predicted labels. Larger diagonal values indicate correct classifications.</p>'+matrixTable(m.labels,m.confusion_matrix);
 }catch(e){document.getElementById('metricCards').textContent='Unable to load model metrics.'}
}
function matrixTable(labels,rows){
 return '<div style="overflow-x:auto"><table class="matrix"><tr><th>Actual ↓ / Predicted →</th>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map((row,i)=>'<tr><th>'+labels[i]+'</th>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
}
renderMoodCards();loadMetrics();
</script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
