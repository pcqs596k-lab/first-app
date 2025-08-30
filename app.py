
from flask import Flask, render_template, request, jsonify
from learning_logic import LearningAssistant
from werkzeug.exceptions import BadRequest

app = Flask(__name__)

print("学習アシスタントを初期化しています...")
assistant = LearningAssistant()
print("初期化完了。サーバーを起動します。")

# --- ページ表示ルート ---

@app.route('/')
def home():
    """ホームページを表示"""
    return render_template('home.html')

@app.route('/chat')
def chat_page():
    """チャットページを表示"""
    return render_template('chat.html')

@app.route('/quiz_page')
def quiz_page():
    """クイズページを表示"""
    return render_template('quiz_page.html')

@app.route('/progress')
def progress_page():
    """進捗確認ページを表示"""
    return render_template('progress.html')

# --- APIエンドポイント ---

@app.route('/api/ask', methods=['POST'])
def ask():
    """RAG回答を生成"""
    question = request.get_json().get('question', '')
    if not question: return jsonify({'error': '質問が空です。'}), 400
    try:
        return jsonify({'answer': assistant.get_rag_response(question)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/topics', methods=['GET'])
def get_topics():
    """トピックのリストを取得"""
    return jsonify(assistant.get_topics())

@app.route('/api/quiz', methods=['POST'])
def get_quiz():
    """クイズを生成"""
    try:
        # request.get_json()が失敗した場合にBadRequestを捕捉
        data = request.get_json(force=True) # force=TrueでContent-Typeを無視してパースを試みる
        topic = data.get('topic')
        quiz_data = assistant.get_quiz(topic)
        if quiz_data.get('error'): return jsonify(quiz_data), 400
        return jsonify(quiz_data)
    except BadRequest as e:
        # JSONパースエラーの場合
        return jsonify({'error': f'リクエストの形式が不正です: {e.description}'}), 400
    except Exception as e:
        # その他のエラー
        return jsonify({'error': str(e)}), 500

@app.route('/api/submit_answer', methods=['POST'])
def submit_answer():
    """クイズの回答を記録"""
    data = request.get_json()
    assistant.submit_quiz_result(data.get('topic'), data.get('is_correct'))
    return jsonify({'status': 'success'})

@app.route('/api/progress', methods=['GET'])
def get_progress():
    """進捗データを取得"""
    return jsonify(assistant.get_progress())

if __name__ == '__main__':
    app.run(debug=True, port=5001)
