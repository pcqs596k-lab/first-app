
import os
import google.generativeai as genai
import random
import json
import sqlite3
from datetime import datetime

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

# --- 定数定義 ---
DOCUMENTS_DIR = "./documents"
VECTOR_STORE_DIR = "./knowledge"
DATABASE_FILE = "./progress.db"
EMBEDDING_MODEL = "models/text-embedding-004"
LLM_MODEL = "gemini-1.5-flash-latest"
# --- ここまで ---

def init_database():
    """データベースを初期化し、テーブルを作成する"""
    conn = sqlite3.connect(DATABASE_FILE)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS quiz_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        topic TEXT NOT NULL,
        is_correct INTEGER NOT NULL, -- 1 for correct, 0 for incorrect
        timestamp DATETIME NOT NULL
    )
    """)
    conn.commit()
    conn.close()

def build_vector_store(force_rebuild=False):
    """
    documentsディレクトリからトピック別にドキュメントを読み込み、ベクトルストアを構築する。
    """
    if not force_rebuild and os.path.exists(VECTOR_STORE_DIR) and os.listdir(VECTOR_STORE_DIR):
        return
    
    print(f"'{DOCUMENTS_DIR}' からドキュメントを読み込んでいます...")
    try:
        all_texts = []
        for topic in os.listdir(DOCUMENTS_DIR):
            topic_path = os.path.join(DOCUMENTS_DIR, topic)
            if not os.path.isdir(topic_path): continue

            print(f"  トピック '{topic}' を読み込み中...")
            loader = DirectoryLoader(topic_path, glob="**/*.md", show_progress=True)
            documents = loader.load()
            for doc in documents:
                doc.metadata["topic"] = topic
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            texts = text_splitter.split_documents(documents)
            all_texts.extend(texts)

        if not all_texts:
            print("ドキュメントが見つかりませんでした。")
            return

        print(f"{len(all_texts)}個のチャンクに分割しました。")
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        print("ベクトルストアを構築・永続化しています...")
        Chroma.from_documents(
            documents=all_texts,
            embedding=embeddings,
            persist_directory=VECTOR_STORE_DIR
        )
        print(f"ベクトルストアの構築が完了しました。")
    except Exception as e:
        print(f"ベクトルストアの構築中にエラーが発生しました: {e}")

class LearningAssistant:
    def __init__(self):
        try:
            genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        except KeyError:
            raise ValueError("環境変数 'GOOGLE_API_KEY' が設定されていません。")

        init_database()
        build_vector_store()

        print("知識データベースを読み込んでいます...")
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        self.vector_store = Chroma(persist_directory=VECTOR_STORE_DIR, embedding_function=embeddings)
        
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        self.chat_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.7)
        self.json_llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.7, model_kwargs={"response_mime_type": "application/json"})

        self.rag_chain = self._create_rag_chain(retriever)
        self.quiz_chain = self._create_quiz_chain()
        print("学習アシスタントの準備が完了しました。")

    def _create_rag_chain(self, retriever):
        template = """
        あなたは優秀な学習アシスタントです。
        以下の参考情報を元に、ユーザーの質問に日本語で分かりやすく回答してください。
        参考情報に記載がない、または関連性が低い場合は、無理に情報を使わずに回答してください。

        参考情報:
        {context}

        質問:
        {question}
        """
        prompt = ChatPromptTemplate.from_template(template)
        return {"context": retriever, "question": RunnablePassthrough()} | prompt | self.chat_llm | StrOutputParser()

    def _create_quiz_chain(self):
        template = """
        以下の情報を基に、三択のクイズを1問作成してください。
        回答はJSON形式で、"question"(問題文), "options"(選択肢の配列), "answer"(正解の選択肢)の3つのキーを持つオブジェクトとしてください。
        選択肢は必ず3つ作成してください。

        情報:
        {context}
        """
        prompt = ChatPromptTemplate.from_template(template)
        return prompt | self.json_llm | JsonOutputParser()

    def get_topics(self):
        return [d for d in os.listdir(DOCUMENTS_DIR) if os.path.isdir(os.path.join(DOCUMENTS_DIR, d))]

    def get_rag_response(self, question: str) -> str:
        return self.rag_chain.invoke(question)

    def get_quiz(self, topic: str = None) -> dict:
        print(f"DEBUG: get_quiz called with topic: {topic}")
        try:
            # Retrieve all documents with their metadata
            all_chroma_docs = self.vector_store.get(include=['documents', 'metadatas'])
            
            if not all_chroma_docs or not all_chroma_docs.get('documents'):
                print("DEBUG: No documents found in vector store.")
                return {"error": "知識がありません。まずはdocumentsフォルダにファイルを追加してください。"}

            available_docs = []
            for i in range(len(all_chroma_docs['documents'])):
                doc_content = all_chroma_docs['documents'][i]
                doc_metadata = all_chroma_docs['metadatas'][i]
                
                if topic is None or doc_metadata.get('topic') == topic:
                    available_docs.append({'content': doc_content, 'metadata': doc_metadata})
            
            if not available_docs:
                print(f"DEBUG: No documents found for topic: {topic}")
                return {"error": f"トピック '{topic}' の知識がありません。"}
            
            selected_doc = random.choice(available_docs)
            random_doc_content = selected_doc['content']
            retrieved_topic = selected_doc['metadata'].get('topic', 'unknown')

            print(f"DEBUG: Selected document content: {random_doc_content[:50]}...")
            print(f"DEBUG: Retrieved topic for quiz: {retrieved_topic}")

            quiz_data = self.quiz_chain.invoke({"context": random_doc_content})
            quiz_data["topic"] = retrieved_topic # Ensure topic is correctly set for submission
            return quiz_data

        except Exception as e:
            print(f"DEBUG: Error in get_quiz: {e}")
            return {"error": f"クイズ生成中にエラーが発生しました: {e}"}

    def submit_quiz_result(self, topic: str, is_correct: bool):
        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO quiz_results (topic, is_correct, timestamp) VALUES (?, ?, ?)",
                       (topic, int(is_correct), datetime.now()))
        conn.commit()
        conn.close()

    def get_progress(self) -> dict:
        conn = sqlite3.connect(DATABASE_FILE)
        cursor = conn.cursor()
        cursor.execute("""
        SELECT topic, SUM(is_correct), COUNT(id)
        FROM quiz_results
        GROUP BY topic
        """)
        rows = cursor.fetchall()
        conn.close()

        progress = {}
        for row in rows:
            topic, correct_count, total_count = row
            progress[topic] = {
                "correct": correct_count,
                "total": total_count,
                "rate": round((correct_count / total_count) * 100) if total_count > 0 else 0
            }
        return progress
