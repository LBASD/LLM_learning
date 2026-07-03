import streamlit as st
import torch

@st.cache_resource
def load_model():
    # Import inside cached loader to avoid Streamlit hot-reload breaking lazy imports.
    from transformers.models.auto.modeling_auto import AutoModelForCausalLM
    from transformers.models.auto.tokenization_auto import AutoTokenizer

    path = r"E:\LLM_learning\bigModel\Qwen1.5-0.5B-Chat"
    tokenizer = AutoTokenizer.from_pretrained(path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = AutoModelForCausalLM.from_pretrained(
            path, device_map="auto", dtype=torch.float16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        model = model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()
st.title("Transformers 本地大模型对话")

# 会话存储历史
if "history" not in st.session_state:
    st.session_state.history = []

# 渲染历史对话
for user_msg, bot_msg in st.session_state.history:
    st.chat_message("user").write(user_msg)
    st.chat_message("assistant").write(bot_msg)

# 输入框
user_input = st.chat_input("输入你的问题...")
if user_input:
    st.chat_message("user").write(user_input)
    prompt = ""
    for u, a in st.session_state.history:
        prompt += f"<|user|>{u}<|assistant|>{a}"
    prompt += f"<|user|>{user_input}<|assistant|>"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            output = model.generate(**inputs, max_new_tokens=1024, temperature=0.7)
            ans = tokenizer.decode(output[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
            st.write(ans)
    st.session_state.history.append((user_input, ans))
