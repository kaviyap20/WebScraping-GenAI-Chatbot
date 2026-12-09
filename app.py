
import streamlit as st

st.set_page_config(
    page_title="GenAI Website Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #141E30, #243B55);
}

.main .block-container {
    max-width: 1000px;
    padding-top: 40px;
}

h1 {
    color: #00D4FF !important;
    text-align: center;
    font-size: 43px !important;
    font-weight: bold;
}

h2, h3, p, label {
    color: white !important;
}

.subtitle {
    text-align: center;
    color: #B8DDEB;
    font-size: 18px;
    margin-bottom: 35px;
}

.stTextInput input {
    background-color: #ffffff;
    color: #111111;
    border-radius: 12px;
    padding: 14px;
    border: 2px solid #00A8CC;
}

.stButton button {
    background: linear-gradient(90deg, #007BFF, #00D4FF);
    color: white;
    border-radius: 12px;
    border: none;
    padding: 12px 28px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background: #00A8CC;
    color: white;
    border: none;
}

[data-testid="stChatMessage"] {
    background-color: rgba(255,255,255,0.09);
    border: 1px solid rgba(0,212,255,0.25);
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 12px;
}

[data-testid="stChatMessage"] p {
    color: white !important;
}

.answer-title {
    color: #00D4FF;
    font-size: 22px;
    font-weight: bold;
    margin-bottom: 12px;
}

hr {
    border-color: #00A8CC;
}

</style>
""", unsafe_allow_html=True)


# Page Heading
st.markdown(
    "<h1>🤖 Web Scraping GenAI Chatbot</h1>",
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Ask questions about the scraped website!</p>',
    unsafe_allow_html=True
)


# Import Libraries
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# Load Resources

@st.cache_resource
def load_resources():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    # Load coding AI model
    model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(model_name)

    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1
    )

    return db, generator, tokenizer



# Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []


# Load Model and Database
try:

    with st.spinner("Loading AI Chatbot..."):

        db, generator , tokenizer = load_resources()

    st.success("AI Chatbot is Ready!")

    st.markdown("### 💬 Ask Your Question")

    question = st.text_input(
        "Enter your question:",
        placeholder="Example: What is Generative AI?",
        key="question_input"
    )

    col1, col2 = st.columns(2)

    with col1:

        get_answer = st.button("🚀 Get Answer")

    with col2:

        clear_chat = st.button("🗑️ Clear Chat")

    if clear_chat:
        st.session_state.messages = []
        st.rerun()

    if get_answer:

        if question.strip():

            with st.spinner("Generating your answer..."):

                docs = db.similarity_search(question, k=5)

                context = "\n".join(
                    doc.page_content for doc in docs
                )

                prompt = f"""
You are a helpful programming assistant.

Use the following context to answer the question.

If the question asks for code:
- Give complete working code.
- Use proper syntax.
- Explain the code briefly.

If the question asks for theory:
- Give a simple and clear explanation.
- Do not repeat sentences.

Context: {context}

Question: {question}

Answer:
"""

                result = generator(
                    prompt,
                    max_new_tokens=150,
                    do_sample=False,
                    num_beams=4
                )

                answer = result[0]["generated_text"].strip()

                st.session_state.messages.append(
                    {"role": "user", "content": question}
                )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

        else:

            st.warning("Please enter a question.")


    # Display Chat History
    st.markdown("---")
    st.markdown("### 💡 Chat History")

    for message in st.session_state.messages:

        if message["role"] == "user":

            with st.chat_message("user", avatar="👤"):
                st.write(message["content"])

        else:

            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(
                    '<div class="answer-title">AI Answer</div>',
                    unsafe_allow_html=True
                )
                st.write(message["content"])


except Exception as e:

    st.error(f"Error: {e}")
